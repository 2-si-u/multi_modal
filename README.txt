한국어 CLIP 이미지 검색 | 실행 안내

압축을 풀고 해당 폴더에서 터미널을 연다. Python 3.11 또는 3.12 환경을 권장한다.
기존 PyTorch 환경을 사용할 경우 먼저 python -c "import torch; print(torch.__version__)"로 확인한다.

1. 의존성 설치
python -m pip install -r requirements.txt

2. 기본 실행 (문항 1)
python clip_search.py

3. 한·영 혼합 검색 예시
python clip_search.py --query "강아지 dog 사진" --top-k 5 --batch-size 16 --limit 500

4. 수업 연계 선택 실습 (문항 1의 기본 검색에는 필요 없음)
python clip_search.py --epochs 1 --limit 500 --query "강아지 사진"
train 앞 500장의 라벨을 한국어 클래스 문장과 연결하고 CLIP의 이미지 투영층만 학습한다.
다른 층은 고정한다. 같은 클래스가 여러 번 등장해도 같은 정답을 쓰도록 10개 문장에 대한
교차 엔트로피를 사용한다. test 앞 500장으로 검색하며 가중치는 실행 종료 시 폐기된다.
학습 효과는 보장되지 않는다. 조건 선택이 필요하면 train에서 별도 검증 세트를 분리한다.

기본 설정
--dataset-id uoft-cs/cifar10 --split test --image-col img
--model-id Bingsu/clip-vit-base-patch32-ko
다른 데이터셋은 Hugging Face Image 형식의 열과 실제 split 이름을 지정한다.
모델은 CLIPModel 및 CLIPProcessor와 호환되어야 한다. --epochs 기본값은 0이다.
--limit은 검사할 앞부분의 행 수다. 원본 다운로드 용량을 제한하지는 않는다.
최초 실행은 인터넷 연결이 필요하다. 가중치와 데이터셋은 Hugging Face 기본 캐시에 저장된다.
CUDA 사용이 가능하면 GPU를 사용하며 그 외에는 CPU로 실행한다.

결과 확인
작업 폴더의 results/실행시각/에 순위별 PNG, ranking.csv, query.txt가 생성된다.
row_id는 선택한 split의 0부터 시작하는 행 번호다. score는 코사인 유사도이며 확률이 아니다.
동일 인덱스에 여러 번 질의하려면 build_index 반환값을 재사용해 search를 호출한다.
