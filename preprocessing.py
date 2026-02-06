import os
from PIL import Image
import config
from utils.voc_parser import parse_annotations
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import torch

SUBSETS = [
    ('VOC2012_train_val/VOC2012_train_val', 'train_val'),
    ('VOC2012_test/VOC2012_test', 'test') 
]

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def preprocess_data():
    """
    Reads VOC XML annotations, crops objects from images, resizes them,
    and saves them into class-specific directories in data/processed.
    """
    processed_dir = os.path.join(config.DATA_PATH, "processed")
    ensure_dir(processed_dir)
    
    print(f"Preprocessing data into {processed_dir}...")
    
    count = 0
    for sub_path, subset_name in SUBSETS:
        full_sub_path = os.path.join(config.DATA_PATH, sub_path)
        annotations_dir = os.path.join(full_sub_path, "Annotations")
        images_dir = os.path.join(full_sub_path, "JPEGImages")
        
        if not os.path.exists(annotations_dir):
            print(f"Warning: {annotations_dir} not found. Skipping {subset_name}.")
            continue
            
        print(f"Processing {subset_name} data from {annotations_dir}...")
        
        xml_files = [f for f in os.listdir(annotations_dir) if f.endswith('.xml')]
        
        for xml_file in xml_files:
            xml_path = os.path.join(annotations_dir, xml_file)
            
            # Parse annotations
            try:
                objects = parse_annotations(xml_path)
            except Exception as e:
                print(f"Error parsing {xml_file}: {e}")
                continue
            
            if not objects:
                continue
                
            # Load image
            image_file = xml_file.replace('.xml', '.jpg')
            image_path = os.path.join(images_dir, image_file)
            
            if not os.path.exists(image_path):
                image_path = os.path.join(images_dir, image_file.replace('.jpg', '.jpeg'))
                if not os.path.exists(image_path):
                    continue
                
            try:
                with Image.open(image_path) as img:
                    img = img.convert("RGB")
                    
                    for i, obj in enumerate(objects):
                        label = obj['label']
                        bbox = obj['bbox']
                        
                        # Create label directory
                        label_dir = os.path.join(processed_dir, label)
                        ensure_dir(label_dir)
                        
                        # Crop
                        # VOC bbox is 1-based usually
                        crop_box = (bbox['xmin'], bbox['ymin'], bbox['xmax'], bbox['ymax'])
                        
                        # Validate box
                        if crop_box[0] >= crop_box[2] or crop_box[1] >= crop_box[3]:
                            continue

                        try:
                            crop = img.crop(crop_box)
                            
                            # Resume resampling using standard LANCZOS if available, else standard resize
                            resample_method = getattr(Image, 'Resampling', Image).LANCZOS
                            crop = crop.resize((config.IMAGE_SIZE, config.IMAGE_SIZE), resample_method)
                            
                            # Save
                            # Unique name: imagename_objIndex.jpg
                            save_name = f"{os.path.splitext(image_file)[0]}_{i}.jpg"
                            save_path = os.path.join(label_dir, save_name)
                            crop.save(save_path)
                            count += 1
                            
                            if count % 100 == 0:
                                print(f"Processed {count} objects...", end='\r')
                            
                        except Exception as e:
                            print(f"Error processing object {i} in {xml_file}: {e}")
                            
            except Exception as e:
                print(f"Error opening image {image_path}: {e}")

    print(f"\nPreprocessing complete. Total objects processed: {count}")

def get_training_data(val_split=0.2):
    """
    Returns train and validation datasets from the processed data folder.
    """
    processed_dir = os.path.join(config.DATA_PATH, "processed")
    
    # 1. Image transformations (Resize is already done in preprocessing, so just ToTensor)
    # Adding some augmentation for training could be good, but starting simple.
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # ImageNet stats
    ])
    
    dataset = datasets.ImageFolder(root=processed_dir, transform=transform)
    
    # 2. Split into train/val
    # We use a fixed seed for reproducibility during tuning
    generator = torch.Generator().manual_seed(42)
    train_size = int((1 - val_split) * len(dataset))
    val_size = len(dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size], generator=generator)
    
    return train_dataset, val_dataset

if __name__ == "__main__":
    preprocess_data()
