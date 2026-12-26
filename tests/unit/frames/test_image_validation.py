import io

from PIL import Image

from yolo_factory.frames import image_validation


def test_rejects_excessive_pixels_before_decoding(monkeypatch):
    stream = io.BytesIO()
    Image.new('RGB', (20, 20)).save(stream, format='PNG')
    monkeypatch.setattr(image_validation, 'MAX_IMAGE_PIXELS', 399)
    assert '像素超过安全上限' in image_validation.image_validation_error('large.png', stream.getvalue())


def test_rejects_file_size_limit(monkeypatch):
    monkeypatch.setattr(image_validation, 'MAX_IMAGE_BYTES', 4)
    assert image_validation.image_validation_error('large.jpg', b'12345') == '文件超过 50 MB 上限'
