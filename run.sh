export CUDA_VISIBLE_DEVICES=3

python DeepSeek-OCR-master/DeepSeek-OCR-vllm/run_dpsk_ocr_pdf.py \
  --input /data/books/modern_books/chinese/continue \
  --output /data/books/mmd \
  --model /home/ynliu/models/DeepSeek-OCR
