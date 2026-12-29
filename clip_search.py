"""문항 1. 한국어 CLIP 이미지 검색. 실행 예시는 README.txt 참조."""
import argparse
from datetime import datetime
from io import BytesIO
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from datasets import Image as HFImage, load_dataset
from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from transformers import CLIPModel, CLIPProcessor

DATASET_ID = "uoft-cs/cifar10"
MODEL_ID = "Bingsu/clip-vit-base-patch32-ko"
CLASSES = ["비행기", "자동차", "새", "고양이", "사슴", "강아지", "개구리", "말", "배", "트럭"]


def read_image(value):
    # 자동 디코딩을 끄고 행별로 열어 손상된 파일이 배치 전체를 중단하지 않게 한다.
    if not value:
        return None
    try:
        source = BytesIO(value["bytes"]) if value.get("bytes") is not None else value.get("path")
        if not source:
            return None
        with Image.open(source) as img:
            img.load()
            return ImageOps.exif_transpose(img).convert("RGB")
    except (OSError, ValueError, TypeError, SyntaxError, Image.DecompressionBombError):
        return None


def prepare_data(dataset_id, split, image_col, limit):
    dataset = load_dataset(dataset_id, split=split)
    if image_col not in dataset.column_names:
        raise ValueError(f"이미지 열을 확인하세요. 사용 가능한 열 {dataset.column_names}")
    dataset = dataset.cast_column(image_col, HFImage(decode=False))
    rows = []
    n = min(limit, len(dataset))
    for i in range(n):
        row = dataset[i]
        rows.append((i, read_image(row[image_col]), row.get("label")))
    df = pd.DataFrame(rows, columns=["row_id", "image", "label"])
    df = df.dropna(subset=["image"]).reset_index(drop=True)
    print(f"{split} 전체 {len(dataset)}장 / 검사 {n}장 / 제외 {n-len(df)}장")
    if df.empty:
        raise ValueError("검색 또는 학습에 사용할 수 있는 이미지가 없습니다.")
    return df


def preprocess_data(sentences, processor, model):
    # 토크나이저가 정수 ID와 마스크를 만들고, 텍스트 인코더가 실수 벡터를 만든다.
    tokens = processor.tokenizer(
        sentences, padding=True, truncation=True,
        max_length=model.config.text_config.max_position_embeddings, return_tensors="pt"
    )
    features = model.get_text_features(
        input_ids=tokens.input_ids.to(model.device),
        attention_mask=tokens.attention_mask.to(model.device)
    )
    return F.normalize(features.float(), dim=-1)


def image_features(df, indices, processor, model):
    images = df.iloc[indices.tolist()]["image"].tolist()
    pixels = processor(images=images, return_tensors="pt").pixel_values.to(model.device)
    return F.normalize(model.get_image_features(pixel_values=pixels).float(), dim=-1)


def train_model(model, processor, train_df, batch_size, epochs):
    # 선택 실습. 원래 CLIP 구조를 유지하고 이미지 투영층만 미세조정한다.
    train_df = train_df.dropna(subset=["label"]).reset_index(drop=True)
    if train_df.empty:
        raise ValueError("학습용 라벨이 없습니다.")
    train_dataloader = DataLoader(range(len(train_df)), batch_size=batch_size, shuffle=True)
    model.requires_grad_(False)
    model.visual_projection.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.visual_projection.parameters(), lr=1e-5)
    with torch.no_grad():
        texts = preprocess_data([f"{name} 사진" for name in CLASSES], processor, model)
    model.visual_projection.train()
    for epoch in range(epochs):
        total = 0.0
        for indices in train_dataloader:
            labels = train_df.iloc[indices.tolist()]["label"].tolist()
            y = torch.tensor(labels, dtype=torch.long, device=model.device)
            optimizer.zero_grad()
            images = image_features(train_df, indices, processor, model)
            logits = model.logit_scale.exp() * (images @ texts.T)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        print(f"epoch {epoch+1} / 평균 손실 {total/len(train_df):.4f}")
    model.eval()


@torch.inference_mode()
def build_index(df, model, processor, batch_size):
    model.eval()
    test_dataloader = DataLoader(range(len(df)), batch_size=batch_size, shuffle=False)
    vectors = []
    for indices in test_dataloader:
        vectors.append(image_features(df, indices, processor, model).cpu())
    return torch.cat(vectors, dim=0)


@torch.inference_mode()
def search(query, df, index, model, processor, top_k=5, output="results"):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("검색 문장을 입력하세요.")
    if top_k < 1:
        raise ValueError("top_k는 1 이상이어야 합니다.")
    query = query.strip()
    text = preprocess_data([query], processor, model).cpu()
    scores = (index @ text.T).squeeze(1)  # 단위 벡터의 내적 = 코사인 유사도
    values, positions = torch.topk(scores, k=min(top_k, len(df)))
    folder = Path(output) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    results = []
    for rank, (pos, score) in enumerate(zip(positions.tolist(), values.tolist()), 1):
        row = df.iloc[pos]
        name = f"rank_{rank:02d}_id_{row.row_id}.png"
        row.image.save(folder / name)
        results.append(dict(rank=rank, row_id=int(row.row_id), score=score, file=name))
    pd.DataFrame(results).to_csv(folder / "ranking.csv", index=False, encoding="utf-8-sig")
    (folder / "query.txt").write_text(query, encoding="utf-8")
    print(f"저장 위치 {folder}")
    return results


def main():
    parser = argparse.ArgumentParser(description="한국어 CLIP 이미지 검색")
    parser.add_argument("--dataset-id", default=DATASET_ID)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--image-col", default="img")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--query", default="강아지 사진")
    parser.add_argument("--epochs", type=int, default=0)
    args = parser.parse_args()
    if not args.query.strip():
        parser.error("빈 질의는 검색할 수 없습니다.")
    if min(args.limit, args.batch_size, args.top_k) < 1 or args.epochs < 0:
        parser.error("limit, batch-size, top-k는 양수이고 epochs는 0 이상이어야 합니다.")
    if args.epochs and (args.dataset_id != DATASET_ID or args.split != "test"):
        parser.error("선택 학습은 CIFAR-10 train 학습 및 test 검색 조합만 지원합니다.")
    torch.manual_seed(2026)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("실행 장치", device)
    test_df = prepare_data(args.dataset_id, args.split, args.image_col, args.limit)
    processor = CLIPProcessor.from_pretrained(args.model_id, use_fast=False)
    model = CLIPModel.from_pretrained(args.model_id).to(device).eval()
    if args.epochs:
        train_df = prepare_data(args.dataset_id, "train", args.image_col, args.limit)
        train_model(model, processor, train_df, args.batch_size, args.epochs)
    index = build_index(test_df, model, processor, args.batch_size)
    results = search(args.query, test_df, index, model, processor, args.top_k)
    for item in results:
        print(item)


if __name__ == "__main__":
    main()
