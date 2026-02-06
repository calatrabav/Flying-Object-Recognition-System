# Handles reading and parsing PASCAL VOC XML annotation files.
import xml.etree.ElementTree as ET

'''Returns bounding box coordinates and class labels (e.g., 'aeroplane').'''
def parse_annotations(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    annotations = []
    for obj in root.findall('object'):
        label = obj.find('name').text
        bndbox = obj.find('bndbox')
        bbox = {
            'xmin': int(float(bndbox.find('xmin').text)),
            'ymin': int(float(bndbox.find('ymin').text)),
            'xmax': int(float(bndbox.find('xmax').text)),
            'ymax': int(float(bndbox.find('ymax').text))
        }
        annotations.append({'label': label, 'bbox': bbox})

    return annotations