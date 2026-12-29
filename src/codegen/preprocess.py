def preprocess(images):
    """Raw uint8 HWC samples or local image paths → normalized NHWC."""
    h, w, c = INPUT_SHAPE
    h, w = h - 2 * BORDER, w - 2 * BORDER
    result = []
    for image in images:
        if isinstance(image, (str, Path)):
            from PIL import Image, ImageOps
            with Image.open(image) as im:
                if max(im.size) > 8192 or im.width * im.height > 12000000:
                    raise ValueError("Image exceeds browser limits")
                image = np.asarray(ImageOps.exif_transpose(im).convert("RGBA"))
        x = np.asarray(image)
        if x.ndim == 2:
            x = x[..., None]
        rows = ((np.arange(h) + .5) * x.shape[0] / h).astype(int)
        cols = ((np.arange(w) + .5) * x.shape[1] / w).astype(int)
        x = x[rows[:, None], cols, :].astype(np.float64) / 255
        if x.shape[-1] == 4:
            x = x[..., :3] * x[..., 3:]
        if x.shape[-1] == 3 and c == 1:
            x = (x @ [.2126, .7152, .0722])[..., None]
        if x.shape[-1] == 1 and c == 3:
            x = np.repeat(x, 3, axis=-1)
        if BORDER:
            x = np.pad(x, ((BORDER, BORDER), (BORDER, BORDER), (0, 0)))
        result.append((x.astype(np.float32) - np.asarray(MEAN)) / STD)
    return np.asarray(result, dtype=np.float32)
