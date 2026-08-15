import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image

from ResizeSuperX import ResizeSuperX, build_parser as build_single_parser
from ResizeSuperXBatch import ResizeSuperXBatch, build_parser as build_batch_parser
import utils.SuperXUtilities as SuperXUtilities


class TestCliContract(unittest.TestCase):
    def test_denoise_false_string_is_false(self):
        args = build_single_parser().parse_args([
            '--image_input', 'a.png',
            '--image_output', 'b.png',
            '--denoise_input_image', 'False',
        ])
        self.assertIs(args.denoise_input_image, False)

    def test_batch_denoise_false_string_is_false(self):
        args = build_batch_parser().parse_args([
            '--image_input_folder', 'in',
            '--image_output_folder', 'out',
            '--denoise_input_image', 'False',
        ])
        self.assertIs(args.denoise_input_image, False)

    def test_scale_16_rejected(self):
        parser = build_single_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args([
                '--image_input', 'a.png',
                '--image_output', 'b.png',
                '--scale', '16',
            ])

    def test_scale_8_accepted(self):
        args = build_single_parser().parse_args([
            '--image_input', 'a.png',
            '--image_output', 'b.png',
            '--scale', '8',
        ])
        self.assertEqual(args.scale, 8)

    def test_invalid_scale_raises_value_error(self):
        app = ResizeSuperX('models', str(ROOT / 'test/inputs/bird.png'), '/tmp/out.png', 4, False, None, 'cpu', 0)
        with self.assertRaises(ValueError) as ctx:
            app.processStepEnlargeX('cpu', app.image_input, app.image_output, app.modelFolderPath, scaleToApply=4)
        self.assertIn('scale', str(ctx.exception).lower())


class TestDeviceSelection(unittest.TestCase):
    def test_cuda_colon_index_is_honored_when_cuda_exists(self):
        with patch.object(SuperXUtilities.torch.cuda, 'is_available', return_value=True), \
             patch.object(SuperXUtilities.torch.cuda, 'device_count', return_value=2):
            self.assertEqual(SuperXUtilities.getCudaDeviceName('cuda:1', 0), 'cuda:1')

    def test_none_prefers_cuda_when_available(self):
        with patch.object(SuperXUtilities.torch.cuda, 'is_available', return_value=True), \
             patch.object(SuperXUtilities.torch.cuda, 'device_count', return_value=1):
            self.assertEqual(SuperXUtilities.getCudaDeviceName(None, 0), 'cuda:0')

    def test_none_falls_back_to_cpu_without_cuda(self):
        with patch.object(SuperXUtilities.torch.cuda, 'is_available', return_value=False):
            self.assertEqual(SuperXUtilities.getCudaDeviceName(None, 0), 'cpu')
            self.assertEqual(SuperXUtilities.getCudaDeviceName('cuda:1', 0), 'cpu')

    def test_vram_uses_resolved_cuda_index(self):
        with patch.object(SuperXUtilities.torch.cuda, 'is_available', return_value=True), \
             patch.object(SuperXUtilities.torch.cuda, 'device_count', return_value=2), \
             patch.object(SuperXUtilities, 'get_gpu_memory', return_value=12 * 1024**3) as mem:
            app = ResizeSuperX('models', 'a.png', 'b.png', 2, False, None, 'cuda:1', 0)
            self.assertEqual(app.device, 'cuda:1')
            mem.assert_called_once_with(1)

    def test_invalid_gpu_index_raises(self):
        with patch.object(SuperXUtilities.torch.cuda, 'is_available', return_value=True), \
             patch.object(SuperXUtilities.torch.cuda, 'device_count', return_value=1):
            with self.assertRaises(ValueError):
                SuperXUtilities.getCudaDeviceName('cuda', 5)

    def test_get_gpu_memory_invalid_index_raises(self):
        with patch.object(SuperXUtilities.torch.cuda, 'is_available', return_value=True), \
             patch.object(SuperXUtilities.torch.cuda, 'device_count', return_value=1):
            with self.assertRaises(ValueError):
                SuperXUtilities.get_gpu_memory(9)


class TestModelLoad(unittest.TestCase):
    def test_torch_load_passes_map_location_and_unwraps_module(self):
        fake_module = MagicMock()
        fake_module.state_dict.return_value = {'w': 1}
        with patch('utils.SuperXUtilities.torch.load', return_value=fake_module) as load:
            state = SuperXUtilities.load_model_state_dict('models/x.pth', 'cpu')
        self.assertEqual(state, {'w': 1})
        load.assert_called_once_with('models/x.pth', map_location='cpu', weights_only=True)

    def test_torch_load_falls_back_when_weights_only_fails(self):
        fake_module = MagicMock()
        fake_module.state_dict.return_value = {'w': 2}
        with patch('utils.SuperXUtilities.torch.load', side_effect=[RuntimeError('unsafe'), fake_module]) as load:
            state = SuperXUtilities.load_model_state_dict('models/x.pth', 'cpu')
        self.assertEqual(state, {'w': 2})
        self.assertEqual(load.call_args_list[0].kwargs['weights_only'], True)
        self.assertEqual(load.call_args_list[1].kwargs['weights_only'], False)
        self.assertEqual(load.call_args_list[1].kwargs['map_location'], 'cpu')


class TestTiling(unittest.TestCase):
    def test_last_tile_crop_stays_inside_image(self):
        app = ResizeSuperX('models', 'a.png', 'b.png', 2, False, None, 'cpu', 0)
        img = Image.new('RGB', (200, 200), (255, 0, 0))
        tiles, original = app.break_into_tiles_pad(None, img, 166, 45)
        self.assertEqual(original, (200, 200))
        self.assertGreater(len(tiles), 1)
        for tile in tiles:
            width, height = tile.paddedimage.size
            self.assertLessEqual(width, 200)
            self.assertLessEqual(height, 200)


class TestBatchListing(unittest.TestCase):
    def test_lists_uppercase_and_jpeg(self):
        batch = ResizeSuperXBatch('models', 'in', 'out', 2, False, None, 'cpu', 0)
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, 'a.JPG').write_bytes(b'x')
            Path(tmp, 'b.jpeg').write_bytes(b'x')
            Path(tmp, 'c.PNG').write_bytes(b'x')
            Path(tmp, 'notes.txt').write_bytes(b'x')
            found = {os.path.basename(p) for p in batch.getListOfFiles(tmp)}
            self.assertEqual(found, {'a.JPG', 'b.jpeg', 'c.PNG'})

    def test_empty_folder_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp_in, tempfile.TemporaryDirectory() as tmp_out:
            batch = ResizeSuperXBatch('models', tmp_in, tmp_out, 2, False, None, 'cpu', 0)
            with self.assertRaises(SystemExit) as ctx:
                batch.run()
            self.assertNotEqual(ctx.exception.code, 0)


class TestRequirements(unittest.TestCase):
    def test_requirement_txt_uses_pep508_operators(self):
        text = (ROOT / 'requirement.txt').read_text()
        spec = re.compile(r'^[A-Za-z0-9_.-]+(\[[^\]]+\])?\s*(~=|==|!=|<=|>=|<|>|===)')
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            self.assertRegex(line, spec, f'invalid requirement: {line}')


if __name__ == '__main__':
    unittest.main()
