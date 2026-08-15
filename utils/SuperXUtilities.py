import argparse
import torch
from torch import nn
import numpy as np
from PIL import Image
import cv2
from utils.TileMax import TileMax
from utils.BaseResizeSuperX import BaseResizeSuperX


def load_model_state_dict(path: str, device: str):
    try:
        loaded = torch.load(path, map_location=device, weights_only=True)
    except Exception:
        loaded = torch.load(path, map_location=device, weights_only=False)
    if isinstance(loaded, dict):
        nested = loaded.get('state_dict')
        if isinstance(nested, dict):
            return nested
        return loaded
    return loaded.state_dict()


def parse_bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ('true', '1', 'yes', 'y'):
        return True
    if text in ('false', '0', 'no', 'n'):
        return False
    raise argparse.ArgumentTypeError(f'expected true/false, got {value!r}')

def sharpen_image(pil_image: Image, sharpen_amount: float):
    '''
    Apply sharpening to a PIL image.
    '''
    # Load the image
    image = np.array(pil_image)

    # Apply the sharpening kernel
    sharpened = sharpen_image_tensor(image, kernel_size=(5, 5), amount=sharpen_amount)

    img = Image.fromarray(sharpened)

    return img

def sharpen_image_tensor(image_tensor: np.array, kernel_size: tuple[int ,int ] =(5, 5), amount: float =1.0) -> np.array:
    '''
    Apply sharpening to an image Tensor.
    '''
    # Apply Gaussian Blur
    blurred = cv2.GaussianBlur(image_tensor, kernel_size, 0)
    # Sharpen the image
    sharpened = cv2.addWeighted(image_tensor, 1 + amount, blurred, -amount, 0)
    return sharpened

def denoise_smooth_image(pil_image: Image, diameter_each_pixel_neighborhood: int, sigma_color: int, sigma_space: int):
    '''
    d: Diameter of each pixel neighborhood.
    sigmaColor: Value of σ  in the color space. The greater the value, the colors farther to each other will start to get mixed.
    sigmaSpace: Value of  σ  in the coordinate space. The greater its value, the more further pixels will mix together, given that their colors lie within the sigmaColor range.
    '''
    numpy_image = np.array(pil_image)
    numpy_image_filtered = cv2.bilateralFilter(numpy_image, d=diameter_each_pixel_neighborhood, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    return Image.fromarray(numpy_image_filtered)

def generate_image(baseResizeSuperX: BaseResizeSuperX, scale: int, model: nn.Module, fn: str, tile: Image=None) -> Image:
    '''
    Take a tile image as input and apply the super-resolution model to it.
    Return the enhanced tile image as PIL image.
    '''
    # Load images
    if tile is None:
        with Image.open(fn) as opened:
            img = opened.convert('RGB')
    else:
        img = tile.convert('RGB')

    enhanced_image = baseResizeSuperX.apply_model(model, img)

    return enhanced_image

def get_gpu_memory(gpu_index: int):
    '''
    Check how much GPU ram is available.
    '''
    if not torch.cuda.is_available():
        print("No GPU available")
        return None

    count = torch.cuda.device_count()
    if gpu_index < 0 or gpu_index >= count:
        raise ValueError(f'gpu_index {gpu_index} is out of range (0..{count - 1})')
    return torch.cuda.get_device_properties(gpu_index).total_memory

def getPerformanceTileMax(device: str, gpu_ram: int | None) -> TileMax:
    '''
    Provide working tested values of tile's size based on the GPU memory available, for trained 2x, 16x and 32x.
    '''
    if device != 'cpu':
        # code here has been tested for 24GB or 12GB GPU ram
        if gpu_ram <= 12 * 1024**3: # 12  GB
            return TileMax(max_16=128, max_8=256, max_2=1024)
        elif gpu_ram <= 24 * 1024**3: # 24GB
            return TileMax(max_16=256, max_8=384, max_2=1536)
        elif gpu_ram > 24 * 1024**3: # 24GB+
            return TileMax(max_16=512, max_8=512, max_2=1536)

    return TileMax(max_16=256, max_8=384, max_2=1536) # default for cpu and any unknown

def getCudaDeviceName(deviceName: str ="cuda", gpuNumber: int =0):
    index = gpuNumber if gpuNumber is not None else 0

    if deviceName is None or str(deviceName).strip() == '':
        want_cuda = True
    else:
        name = str(deviceName).strip().lower()
        if name == 'cpu':
            return 'cpu'
        if name == 'cuda':
            want_cuda = True
        elif name.startswith('cuda:'):
            want_cuda = True
            try:
                index = int(name.split(':', 1)[1])
            except ValueError as exc:
                raise ValueError(f'invalid device name: {deviceName}') from exc
        else:
            raise ValueError(f'unknown device {deviceName!r}; use cpu, cuda, or cuda:N')

    if not want_cuda or not torch.cuda.is_available():
        return 'cpu'

    count = torch.cuda.device_count()
    if index < 0 or index >= count:
        raise ValueError(f'gpu_index {index} is out of range (0..{count - 1})')
    return f'cuda:{index}'


def gpu_index_from_device(device: str) -> int | None:
    if device is None or device == 'cpu' or not str(device).startswith('cuda'):
        return None
    if device == 'cuda':
        return 0
    _, _, suffix = device.partition(':')
    return int(suffix) if suffix else 0

def open_PIL_image_as_RGB(image_path: str, existing_pil_image: Image=None):
    if existing_pil_image is None:
        with Image.open(image_path) as image:
            return image.convert('RGB')
    return existing_pil_image.convert('RGB')
