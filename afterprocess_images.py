import os
import cv2
import numpy as np
from PIL import Image
import torch
from segment_anything import sam_model_registry, SamPredictor, SamAutomaticMaskGenerator


CHECKPOINT = "checkpoints/sam_vit_h.pth"
MODEL_TYPE = "vit_h"           # варианты: "vit_h", "vit_l", "vit_b"
IMAGE_PATH = "raw_frames"
OUT_MASK_PATH = "masks"
OUT_RGBA_PATH = "masks"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_sam(checkpoint: str, model_type: str, device: str):
    """Загружает SAM модель."""
    assert os.path.exists(checkpoint), f"Чекпойнт не найден: {checkpoint}"
    sam = sam_model_registry[model_type](checkpoint=checkpoint)
    sam.to(device=device)
    return sam

def predict_with_box(predictor: SamPredictor, box, multimask=True):
    """
    Пример использования прямоугольной подсказки (box).
    box = [x0, y0, x1, y1] в пикселях.
    Возвращает mask (2D boolean) выбранную по наивысшему score.
    """
    masks, scores, logits = predictor.predict(box=np.array(box), multimask_output=multimask)
    # Если multimask_output=True, вернётся несколько масок и scores
    idx = int(np.argmax(scores))
    mask = masks[idx]
    return mask

def predict_with_point(predictor: SamPredictor, point, label=1, multimask=False):
    """
    Пример использования точки-подсказки.
    point = [x, y], label = 1 (foreground) или 0 (background)
    """
    points = np.array([point])
    labels = np.array([label])
    masks, scores, logits = predictor.predict(point_coords=points, point_labels=labels, multimask_output=multimask)
    idx = int(np.argmax(scores))
    return masks[idx]

def save_mask_png(mask: np.ndarray, path: str):
    """Сохраняет булеву маску как grayscale PNG (0/255)."""
    im = Image.fromarray((mask.astype(np.uint8) * 255))
    im.save(path)
    print(f"Mask saved -> {path}")

def save_cutout_rgba(image: np.ndarray, mask: np.ndarray, path: str):
    """
    Сохраняет RGBA: RGB из image + альфа из mask.
    image: HxWx3 uint8, mask: HxW boolean
    """
    pil = Image.fromarray(image)
    alpha = Image.fromarray((mask.astype(np.uint8) * 255))
    pil.putalpha(alpha)
    pil.save(path)
    print(f"Cutout saved -> {path}")

def get_character_mask(image, mask_generator):
    # Генерация всех масок
    masks = mask_generator.generate(image)
    
    if not masks:
        return None
    
    # Критерии для выбора маски персонажа:
    # 1. Размер маски (персонаж обычно занимает значительную часть кадра)
    image_area = image.shape[0] * image.shape[1]
    
    # 2. Положение (персонаж часто в центре)
    center_y, center_x = image.shape[0] // 2, image.shape[1] // 2
    
    best_mask = None
    best_score = -1
    
    for mask_data in masks:
        mask = mask_data["segmentation"]
        
        # Пропускаем слишком маленькие маски
        mask_area = np.sum(mask)
        if mask_area < image_area * 0.01:  # меньше 1% изображения
            continue
            
        # Пропускаем слишком большие маски (возможно, фон)
        if mask_area > image_area * 0.8:   # больше 80% изображения
            continue
        
        # Вычисляем центр масс маски
        y_indices, x_indices = np.where(mask)
        if len(y_indices) == 0:
            continue
            
        mask_center_y = np.mean(y_indices)
        mask_center_x = np.mean(x_indices)
        
        # Расстояние от центра изображения
        distance_to_center = np.sqrt((mask_center_x - center_x)**2 + 
                                    (mask_center_y - center_y)**2)
        
        # Оценка маски (чем ближе к центру и больше - тем лучше)
        # Можно настроить веса
        score = (mask_area / image_area) * 0.7 + \
                (1 - distance_to_center / max(center_x, center_y)) * 0.3
        
        if score > best_score:
            best_score = score
            best_mask = mask
    
    return best_mask

sam = load_sam(CHECKPOINT, MODEL_TYPE, DEVICE)

mask_generator = SamAutomaticMaskGenerator(
    model=sam,
    points_per_side=32,
    pred_iou_thresh=0.88,
    stability_score_thresh=0.92,
)
predictor = SamPredictor(sam)

images_names = os.listdir(IMAGE_PATH)
for image_name in images_names:
    img_pil = Image.open(IMAGE_PATH + '/' + image_name).convert("RGB")
    img = np.array(img_pil)
    predictor.set_image(img)
    mask = get_character_mask(img, mask_generator)
    # masks = mask_generator.generate(img)

    # masks = sorted(masks, key=lambda m: m['predicted_iou'], reverse=True)
    # # Берём самую крупную
    # m = masks[0]
    # mask = m["segmentation"]
    ys, xs = np.where(mask)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    bbox = [x0, y0, x1, y1]


    mask_box = predict_with_box(predictor, bbox, multimask=True)
    save_mask_png(mask_box, OUT_MASK_PATH + '/mask_' + image_name)
    save_cutout_rgba(img, mask_box, OUT_RGBA_PATH + '/cutout_' + image_name)

# point = [200, 200]
# mask_point = predict_with_point(predictor, point, label=1, multimask=False)
# save_mask_png(mask_point, "mask_point.png")
# save_cutout_rgba(img, mask_point, "cutout_point.png")
