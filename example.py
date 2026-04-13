"""ollocr 사용 예제"""

import ollocr

# --- pytesseract 스타일 ---
text = ollocr.image_to_string("sample.png")
print(text)

# 언어 힌트 지정
text = ollocr.image_to_string("sample.png", lang="kor")
print(text)

# --- EasyOCR 스타일 ---
reader = ollocr.Reader(["ko", "en"])

# detail=0: 텍스트 목록만 반환
lines = reader.readtext("sample.png", detail=0)
print(lines)

# detail=1: (bbox, text, confidence) 튜플 반환
results = reader.readtext("sample.png", detail=1)
for bbox, text, conf in results:
    print(f"{text} ({conf:.2f})")

# --- 런타임에 서버 주소 변경 ---
ollocr.configure(base_url="http://172.30.1.4:11434")
