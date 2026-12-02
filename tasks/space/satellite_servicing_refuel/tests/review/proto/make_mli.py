"""generate the blanket texture (cm-scale blotches, periodic) used by simb.py: mli.png"""
import numpy as np, cv2
rng = np.random.default_rng(3)
n = 512
def blur_wrap(x, sig):                       # periodic blur via FFT
    f = np.fft.fftfreq(n)
    g = np.exp(-2 * (np.pi * sig) ** 2 * (f[:, None] ** 2 + f[None, :] ** 2))
    return np.real(np.fft.ifft2(np.fft.fft2(x) * g))
a = blur_wrap(rng.normal(size=(n, n)), 9); b = blur_wrap(rng.normal(size=(n, n)), 3)
x = 0.75 * a / a.std() + 0.35 * b / b.std()
x = np.clip(0.55 + 0.22 * x, 0.15, 1.0)
img = np.stack([x * 255, x * 0.85 * 255, x * 0.45 * 255], 2).astype(np.uint8)
cv2.imwrite("mli.png", img[:, :, ::-1])
