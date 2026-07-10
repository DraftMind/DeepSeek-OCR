import os
import fitz
import img2pdf
import io
import re
import argparse
import ast
from pathlib import Path
from tqdm import tqdm
import torch
from concurrent.futures import ThreadPoolExecutor
 

if torch.version.cuda == '11.8':
    os.environ["TRITON_PTXAS_PATH"] = "/usr/local/cuda-11.8/bin/ptxas"
os.environ['VLLM_USE_V1'] = '0'
# os.environ["CUDA_VISIBLE_DEVICES"] = '1'


from config import MODEL_PATH, INPUT_PATH, OUTPUT_PATH, PROMPT, SKIP_REPEAT, MAX_CONCURRENCY, NUM_WORKERS, CROP_MODE

from PIL import Image, ImageDraw, ImageFont
import numpy as np

from vllm import LLM, SamplingParams
try:
    from vllm.model_executor.models.deepseek_ocr import NGramPerReqLogitsProcessor

    USE_BUILTIN_DEEPSEEK_OCR = True
except ImportError:
    from deepseek_ocr import DeepseekOCRForCausalLM
    from vllm.model_executor.models.registry import ModelRegistry
    from process.ngram_norepeat import NoRepeatNGramLogitsProcessor
    from process.image_process import DeepseekOCRProcessor

    ModelRegistry.register_model("DeepseekOCRForCausalLM", DeepseekOCRForCausalLM)
    USE_BUILTIN_DEEPSEEK_OCR = False

def build_llm(model_path: str, gpu_memory_utilization: float = 0.65, max_num_seqs: int = MAX_CONCURRENCY) -> LLM:
    """Build vLLM instance. Kept as a function so CLI args can override MODEL_PATH."""
    common_kwargs = {
        "model": model_path,
        "enforce_eager": False,
        "max_model_len": 8192,
        "swap_space": 0,
        "max_num_seqs": max_num_seqs,
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": gpu_memory_utilization,
    }
    if USE_BUILTIN_DEEPSEEK_OCR:
        return LLM(
            **common_kwargs,
            trust_remote_code=False,
            logits_processors=[NGramPerReqLogitsProcessor],
        )
    return LLM(
        **common_kwargs,
        hf_overrides={"architectures": ["DeepseekOCRForCausalLM"]},
        block_size=256,
        trust_remote_code=True,
        disable_mm_preprocessor_cache=True,
    )

if USE_BUILTIN_DEEPSEEK_OCR:
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=8192,
        extra_args={
            "ngram_size": 20,
            "window_size": 50,
            "whitelist_token_ids": {128821, 128822},
        },
        skip_special_tokens=False,
        include_stop_str_in_output=True,
    )
else:
    logits_processors = [NoRepeatNGramLogitsProcessor(ngram_size=20, window_size=50, whitelist_token_ids={128821, 128822})] #window for fast；whitelist_token_ids: <td>,</td>
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=8192,
        logits_processors=logits_processors,
        skip_special_tokens=False,
        include_stop_str_in_output=True,
    )


class Colors:
    RED = '\033[31m'
    GREEN = '\033[32m'
    YELLOW = '\033[33m'
    BLUE = '\033[34m'
    RESET = '\033[0m' 

def pdf_to_images_high_quality(pdf_path, dpi=144, image_format="PNG"):
    """
    pdf2images
    """
    images = []
    
    pdf_document = fitz.open(pdf_path)
    
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    
    for page_num in range(pdf_document.page_count):
        page = pdf_document[page_num]

        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        Image.MAX_IMAGE_PIXELS = None

        if image_format.upper() == "PNG":
            img_data = pixmap.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
        else:
            img_data = pixmap.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            if img.mode in ('RGBA', 'LA'):
                background = Image.new('RGB', img.size, (255, 255, 255))
                background.paste(img, mask=img.split()[-1] if img.mode == 'RGBA' else None)
                img = background
        
        images.append(img)
    
    pdf_document.close()
    return images

def pil_to_pdf_img2pdf(pil_images, output_path):

    if not pil_images:
        return
    
    image_bytes_list = []
    
    for img in pil_images:
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        img_buffer = io.BytesIO()
        img.save(img_buffer, format='JPEG', quality=95)
        img_bytes = img_buffer.getvalue()
        image_bytes_list.append(img_bytes)
    
    try:
        pdf_bytes = img2pdf.convert(image_bytes_list)
        with open(output_path, "wb") as f:
            f.write(pdf_bytes)

    except Exception as e:
        print(f"error: {e}")



def re_match(text):
    pattern = r'(<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>)'
    matches = re.findall(pattern, text, re.DOTALL)


    mathes_image = []
    mathes_other = []
    for a_match in matches:
        if '<|ref|>image<|/ref|>' in a_match[0]:
            mathes_image.append(a_match[0])
        else:
            mathes_other.append(a_match[0])
    return matches, mathes_image, mathes_other


def extract_coordinates_and_label(ref_text, image_width, image_height):


    try:
        label_type = ref_text[1]
        cor_list = ast.literal_eval(ref_text[2])
    except Exception as e:
        print(e)
        return None

    return (label_type, cor_list)


def draw_bounding_boxes(image, refs, jdx, images_dir: str | None = None):

    image_width, image_height = image.size
    img_draw = image.copy()
    draw = ImageDraw.Draw(img_draw)

    overlay = Image.new('RGBA', img_draw.size, (0, 0, 0, 0))
    draw2 = ImageDraw.Draw(overlay)
    
    #     except IOError:
    font = ImageFont.load_default()

    img_idx = 0
    
    for i, ref in enumerate(refs):
        try:
            result = extract_coordinates_and_label(ref, image_width, image_height)
            if result:
                label_type, points_list = result
                
                color = (np.random.randint(0, 200), np.random.randint(0, 200), np.random.randint(0, 255))

                color_a = color + (20, )
                for points in points_list:
                    x1, y1, x2, y2 = points

                    x1 = int(x1 / 999 * image_width)
                    y1 = int(y1 / 999 * image_height)

                    x2 = int(x2 / 999 * image_width)
                    y2 = int(y2 / 999 * image_height)

                    if label_type == 'image':
                        try:
                            cropped = image.crop((x1, y1, x2, y2))
                            if images_dir is not None:
                                cropped.save(f"{images_dir}/{jdx}_{img_idx}.jpg")
                        except Exception as e:
                            print(e)
                            pass
                        img_idx += 1
                        
                    try:
                        if label_type == 'title':
                            draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
                            draw2.rectangle([x1, y1, x2, y2], fill=color_a, outline=(0, 0, 0, 0), width=1)
                        else:
                            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                            draw2.rectangle([x1, y1, x2, y2], fill=color_a, outline=(0, 0, 0, 0), width=1)

                        text_x = x1
                        text_y = max(0, y1 - 15)
                            
                        text_bbox = draw.textbbox((0, 0), label_type, font=font)
                        text_width = text_bbox[2] - text_bbox[0]
                        text_height = text_bbox[3] - text_bbox[1]
                        draw.rectangle([text_x, text_y, text_x + text_width, text_y + text_height], 
                                    fill=(255, 255, 255, 30))
                        
                        draw.text((text_x, text_y), label_type, font=font, fill=color)
                    except:
                        pass
        except:
            continue
    img_draw.paste(overlay, (0, 0), overlay)
    return img_draw


def process_image_with_refs(image, ref_texts, jdx, images_dir: str | None = None):
    result_image = draw_bounding_boxes(image, ref_texts, jdx, images_dir=images_dir)
    return result_image


def save_image_crops(image, image_refs, jdx, images_dir: str | None = None):
    """Save only image crops; layout labels and boxes are preserved in *_det.mmd."""
    if images_dir is None:
        return

    image_width, image_height = image.size
    img_idx = 0
    for ref in image_refs:
        result = extract_coordinates_and_label(ref, image_width, image_height)
        if not result:
            continue
        label_type, points_list = result
        if label_type != "image":
            continue
        for points in points_list:
            try:
                x1, y1, x2, y2 = points
                x1 = int(x1 / 999 * image_width)
                y1 = int(y1 / 999 * image_height)
                x2 = int(x2 / 999 * image_width)
                y2 = int(y2 / 999 * image_height)
                image.crop((x1, y1, x2, y2)).save(f"{images_dir}/{jdx}_{img_idx}.jpg")
            except Exception as e:
                print(e)
            img_idx += 1


def process_single_image(image):
    """single image"""
    prompt_in = prompt
    if USE_BUILTIN_DEEPSEEK_OCR:
        return {
            "prompt": prompt_in,
            "multi_modal_data": {"image": image},
        }

    cache_item = {
        "prompt": prompt_in,
        "multi_modal_data": {"image": DeepseekOCRProcessor().tokenize_with_images(images = [image], bos=True, eos=True, cropping=CROP_MODE)},
    }
    return cache_item


def iter_batches(items, batch_size):
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def get_output_paths(input_pdf_path: str, output_dir: str) -> dict[str, str]:
    input_name = Path(input_pdf_path).stem
    output_root = Path(output_dir)
    mmd_dir = output_root / "mmd"
    return {
        "input_name": input_name,
        "mmd_dir": str(mmd_dir),
        "mmd_det": str(mmd_dir / f"{input_name}_det.mmd"),
        "mmd": str(mmd_dir / f"{input_name}.mmd"),
        "layouts_pdf": str(output_root / "layouts" / f"{input_name}_layouts.pdf"),
        "images_dir": str(output_root / "images" / input_name),
    }


def is_existing_output(input_pdf_path: str, output_dir: str) -> bool:
    paths = get_output_paths(input_pdf_path, output_dir)
    required_paths = (paths["mmd"], paths["mmd_det"])
    return all(os.path.exists(path) and os.path.getsize(path) > 0 for path in required_paths)


def prepare_pdf_job(input_pdf_path: str, output_dir: str, overwrite: bool = False):
    """Render and tokenize one PDF, but do not run generation yet."""
    print(f"{Colors.RED}PDF loading .....{Colors.RESET} {input_pdf_path}")

    output_path = output_dir
    os.makedirs(output_path, exist_ok=True)
    os.makedirs(Path(output_path) / "mmd", exist_ok=True)

    paths = get_output_paths(input_pdf_path, output_path)

    if not overwrite and is_existing_output(input_pdf_path, output_path):
        print(f"{Colors.YELLOW}Skip existing output:{Colors.RESET} {paths['mmd']}")
        return None

    images = pdf_to_images_high_quality(input_pdf_path)

    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        batch_inputs = list(
            tqdm(
                executor.map(process_single_image, images),
                total=len(images),
                desc=f"Pre-processed images ({Path(input_pdf_path).name})",
            )
        )

    return {
        "input_pdf_path": input_pdf_path,
        "input_name": paths["input_name"],
        "images": images,
        "batch_inputs": batch_inputs,
        "paths": paths,
    }


def run_generation_for_jobs(jobs, llm: LLM, page_batch_size: int = 0):
    batch_inputs = []
    spans = []
    start = 0
    for job in jobs:
        end = start + len(job["batch_inputs"])
        spans.append((start, end))
        batch_inputs.extend(job["batch_inputs"])
        start = end

    outputs_list = []
    if not batch_inputs:
        return [[] for _ in jobs]

    if page_batch_size <= 0:
        page_batch_size = len(batch_inputs)
    for batch_input in tqdm(
        iter_batches(batch_inputs, page_batch_size),
        total=(len(batch_inputs) + page_batch_size - 1) // page_batch_size,
        desc=f"OCR page batches ({len(jobs)} pdfs, {len(batch_inputs)} pages)",
    ):
        outputs_list.extend(llm.generate(batch_input, sampling_params=sampling_params))

    return [outputs_list[start:end] for start, end in spans]


def write_pdf_outputs(job, outputs_list) -> None:
    input_name = job["input_name"]
    images = job["images"]
    paths = job["paths"]
    images_dir = paths["images_dir"]
    os.makedirs(paths["mmd_dir"], exist_ok=True)
    os.makedirs(str(Path(paths["layouts_pdf"]).parent), exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)

    contents_det = ""
    contents = ""
    jdx = 0
    for output, img in zip(outputs_list, images):
        content = output.outputs[0].text

        if "<｜end▁of▁sentence｜>" in content:  # repeat no eos
            content = content.replace("<｜end▁of▁sentence｜>", "")
        else:
            if SKIP_REPEAT:
                continue

        page_num = f"\n<--- Page Split --->"
        contents_det += content + f"\n{page_num}\n"

        matches_ref, matches_images, mathes_other = re_match(content)
        save_image_crops(img, matches_images, jdx, images_dir=images_dir)

        for idx, a_match_image in enumerate(matches_images):
            # Put images under a per-PDF subfolder to avoid collisions when processing a directory.
            content = content.replace(
                a_match_image,
                f"![](../images/{input_name}/{jdx}_{idx}.jpg)\n",
            )

        for idx, a_match_other in enumerate(mathes_other):
            content = (
                content.replace(a_match_other, "")
                .replace("\\coloneqq", ":=")
                .replace("\\eqqcolon", "=:")
                .replace("\n\n\n\n", "\n\n")
                .replace("\n\n\n", "\n\n")
            )

        contents += content + f"\n{page_num}\n"
        jdx += 1

    with open(paths["mmd_det"], "w", encoding="utf-8") as afile:
        afile.write(contents_det)

    with open(paths["mmd"], "w", encoding="utf-8") as afile:
        afile.write(contents)

    # The visual layout PDF is useful for spot checks, but the structured
    # layout information is fully preserved in *_det.mmd.


def prepare_pdf_jobs(pdf_paths, output_dir: str, overwrite: bool = False):
    jobs = []
    skipped = 0
    failed = 0
    for pdf_path in pdf_paths:
        try:
            job = prepare_pdf_job(str(pdf_path), output_dir, overwrite=overwrite)
            if job is None:
                skipped += 1
            else:
                jobs.append(job)
        except Exception as e:
            failed += 1
            print(f"{Colors.RED}Failed preparing:{Colors.RESET} {pdf_path}: {e}")
    return jobs, {"skipped_or_existing": skipped, "failed": failed}


def process_prepared_jobs(jobs, output_dir: str, llm: LLM, page_batch_size: int = 0):
    if not jobs:
        return {"processed": 0, "failed": 0}

    per_pdf_outputs = run_generation_for_jobs(jobs, llm=llm, page_batch_size=page_batch_size)
    return write_prepared_outputs(jobs, per_pdf_outputs)


def write_prepared_outputs(jobs, per_pdf_outputs):
    processed = 0
    failed = 0
    for job, outputs_list in zip(jobs, per_pdf_outputs):
        try:
            write_pdf_outputs(job, outputs_list)
            processed += 1
        except Exception as e:
            failed += 1
            print(f"{Colors.RED}Failed writing:{Colors.RESET} {job['input_pdf_path']}: {e}")
    return {"processed": processed, "failed": failed}


def process_pdf(input_pdf_path: str, output_dir: str, llm: LLM, page_batch_size: int = 0, overwrite: bool = False) -> None:
    """Process a single PDF file and write outputs into output_dir."""
    job = prepare_pdf_job(input_pdf_path, output_dir, overwrite=overwrite)
    if job is None:
        return
    outputs_list = run_generation_for_jobs([job], llm=llm, page_batch_size=page_batch_size)[0]
    write_pdf_outputs(job, outputs_list)


def pdf_page_count(pdf_path: Path) -> int:
    with fitz.open(pdf_path) as doc:
        return doc.page_count


def build_pdf_batches(pdf_paths, output_dir: str, overwrite: bool, pdf_batch_size: int, max_batch_pages: int):
    batches = []
    current = []
    current_pages = 0
    skipped = 0

    for pdf_path in pdf_paths:
        if not overwrite and is_existing_output(str(pdf_path), output_dir):
            skipped += 1
            continue

        try:
            pages = pdf_page_count(pdf_path)
        except Exception:
            pages = 1

        should_flush = (
            current
            and (
                len(current) >= pdf_batch_size
                or (max_batch_pages > 0 and current_pages + pages > max_batch_pages)
            )
        )
        if should_flush:
            batches.append(current)
            current = []
            current_pages = 0

        current.append(pdf_path)
        current_pages += pages

    if current:
        batches.append(current)

    return batches, skipped


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="DeepSeek-OCR PDF runner (vLLM). Defaults come from config.py, but can be overridden via CLI."
    )
    parser.add_argument(
        "--model",
        "--model_path",
        dest="model_path",
        default=MODEL_PATH,
        help="Model path (local dir or HF repo). Default: config.MODEL_PATH",
    )
    parser.add_argument(
        "--input",
        "--input_path",
        dest="input_path",
        default=INPUT_PATH,
        help="Path to input PDF. Default: config.INPUT_PATH",
    )
    parser.add_argument(
        "--output",
        "--output_path",
        dest="output_path",
        default=OUTPUT_PATH,
        help="Output directory. Default: config.OUTPUT_PATH",
    )
    parser.add_argument("--page-batch-size", type=int, default=0, help="Number of PDF pages per vLLM generate call. 0 means submit all pages in one generate call.")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.65, help="vLLM GPU memory utilization.")
    parser.add_argument("--max-num-seqs", type=int, default=MAX_CONCURRENCY, help="Maximum active sequences scheduled by vLLM.")
    parser.add_argument("--overwrite", action="store_true", help="Re-run PDFs that already have a non-empty .mmd output.")
    parser.add_argument("--limit", type=int, default=0, help="Process only the first N PDFs, useful for smoke tests.")
    parser.add_argument("--num-shards", type=int, default=1, help="Split directory PDFs into this many deterministic shards.")
    parser.add_argument("--shard-index", type=int, default=0, help="Shard index to process, in [0, num_shards).")
    parser.add_argument("--pdf-batch-size", type=int, default=4, help="Number of PDFs to prepare before one vLLM generation pass.")
    parser.add_argument("--max-batch-pages", type=int, default=160, help="Soft maximum pages per multi-PDF generation batch. 0 disables the page cap.")
    parser.add_argument("--prefetch-batches", action="store_true", help="Prepare the next PDF batch on CPU while vLLM processes the current batch.")
    args = parser.parse_args()

    # Override config defaults for this run (some helper funcs reference these globals).
    MODEL_PATH = args.model_path
    INPUT_PATH = args.input_path
    OUTPUT_PATH = args.output_path

    llm = build_llm(MODEL_PATH, gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.max_num_seqs)

    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"Input path not found: {INPUT_PATH}")

    os.makedirs(OUTPUT_PATH, exist_ok=True)

    prompt = PROMPT

    if os.path.isdir(INPUT_PATH):
        pdfs = sorted([p for p in Path(INPUT_PATH).iterdir() if p.is_file() and p.suffix.lower() == ".pdf"])
        if args.num_shards < 1:
            raise ValueError("--num-shards must be >= 1")
        if not 0 <= args.shard_index < args.num_shards:
            raise ValueError("--shard-index must be in [0, num_shards)")
        if args.num_shards > 1:
            pdfs = [p for idx, p in enumerate(pdfs) if idx % args.num_shards == args.shard_index]
        if args.limit:
            pdfs = pdfs[:args.limit]
        if not pdfs:
            raise FileNotFoundError(f"No PDF files found under directory: {INPUT_PATH}")
        batches, skipped_existing = build_pdf_batches(
            pdfs,
            OUTPUT_PATH,
            overwrite=args.overwrite,
            pdf_batch_size=max(1, args.pdf_batch_size),
            max_batch_pages=args.max_batch_pages,
        )
        print(
            f"{Colors.GREEN}Directory batch plan:{Colors.RESET} "
            f"pdfs={len(pdfs)} batches={len(batches)} skipped_existing={skipped_existing} "
            f"pdf_batch_size={args.pdf_batch_size} max_batch_pages={args.max_batch_pages}"
        )
        summary = {"processed": 0, "skipped_or_existing": skipped_existing, "failed": 0}

        if args.prefetch_batches and batches:
            with ThreadPoolExecutor(max_workers=1) as prefetch_executor, ThreadPoolExecutor(max_workers=1) as writer_executor:
                future = prefetch_executor.submit(prepare_pdf_jobs, batches[0], OUTPUT_PATH, args.overwrite)
                write_future = None
                for batch_idx in range(len(batches)):
                    jobs, prep_summary = future.result()
                    if batch_idx + 1 < len(batches):
                        future = prefetch_executor.submit(prepare_pdf_jobs, batches[batch_idx + 1], OUTPUT_PATH, args.overwrite)
                    summary["skipped_or_existing"] += prep_summary["skipped_or_existing"]
                    summary["failed"] += prep_summary["failed"]
                    if jobs:
                        per_pdf_outputs = run_generation_for_jobs(jobs, llm=llm, page_batch_size=args.page_batch_size)
                        if write_future is not None:
                            write_summary = write_future.result()
                            summary["processed"] += write_summary["processed"]
                            summary["failed"] += write_summary["failed"]
                        write_future = writer_executor.submit(write_prepared_outputs, jobs, per_pdf_outputs)
                if write_future is not None:
                    write_summary = write_future.result()
                    summary["processed"] += write_summary["processed"]
                    summary["failed"] += write_summary["failed"]
        else:
            for batch in batches:
                jobs, prep_summary = prepare_pdf_jobs(batch, OUTPUT_PATH, overwrite=args.overwrite)
                summary["skipped_or_existing"] += prep_summary["skipped_or_existing"]
                summary["failed"] += prep_summary["failed"]
                run_summary = process_prepared_jobs(jobs, OUTPUT_PATH, llm=llm, page_batch_size=args.page_batch_size)
                summary["processed"] += run_summary["processed"]
                summary["failed"] += run_summary["failed"]
        print(
            f"{Colors.GREEN}Done.{Colors.RESET} "
            f"processed={summary['processed']} "
            f"skipped_or_existing={summary['skipped_or_existing']} "
            f"failed={summary['failed']}"
        )
    else:
        process_pdf(INPUT_PATH, OUTPUT_PATH, llm=llm, page_batch_size=args.page_batch_size, overwrite=args.overwrite)
