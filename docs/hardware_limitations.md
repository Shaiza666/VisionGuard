# Hardware limitations

Verified machine for this project:

| Item | Value |
| --- | --- |
| Operating system | Windows |
| RAM | 8 GB |
| GPU | Intel HD Graphics 520 |
| NVIDIA GPU | None |
| CUDA | Not available on this laptop. The default config stays on CPU. `runtime.device: auto` uses CUDA only when the installed PyTorch can see a GPU, and `cuda` raises if it cannot. |
| Training device | CPU in `configs/default.yaml` |

PyTorch will not be pointed at the Intel GPU. DirectML and other non-CUDA GPU backends are out of scope. On this laptop, leave `runtime.device` at `cpu`.

## Settings that protect memory

| Setting | Value in this release | Reason |
| --- | --- | --- |
| Image size | 128×128 | Feature maps stay 16×16 at `layer2`. |
| Batch size | 1, or at most 2 | One forward pass at a time. |
| DataLoader workers | 0 | Extra worker processes duplicate memory on Windows. |
| Backbone | ResNet-18 | WideResNet-50-2 is implemented and kept out of this default file. Use `configs/wide_resnet50.yaml` on a machine that can hold it. |
| Patch reservoir | 8192 vectors | The full nominal patch matrix is not kept. |
| Coreset cap | 2048 vectors | Bounds the exact nearest-neighbour search. |
| Categories at once | One | `train.py` finishes a category before starting the next. |

The dataset class opens one image per index. The memory builder may hold the reservoir, which at 8192 vectors of 384 float32 values is about 13 MB, plus the current batch. That is the intended peak feature storage. Other applications should still be closed during a real build.

The 22 November 2026 measurement used this image size, batch size, and worker count on a Linux Xeon with 16387328 kB `MemTotal`, not on this 8 GB Windows laptop. WideResNet-50-2 was run there too, still at 128×128 and batch size 1. Peak RSS and wall clock are in `docs/results.md`. Those timings are not a laptop benchmark.

## Environment inspected at setup

The setup session found Python 3.12.10 at `C:\Users\user\AppData\Local\Programs\Python\Python312\python.exe`. A project virtual environment was then created at `.venv` with CPU wheels `torch==2.15.0+cpu` and `torchvision==0.29.2+cpu`, plus NumPy 2.5.5, Pillow 13.0.0, PyYAML 6.0.3, Streamlit 1.67.0, and pytest 9.2.0. Those pins are in `requirements.txt`. No CUDA wheel was installed.

```text
py -3 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` points pip at the CPU PyTorch index. The bottle and hazelnut sidecars from the measured run record `torch` 2.15.0+cpu and `torchvision` 0.29.2+cpu, the same pins as that file. A later run should still read its own sidecar rather than assuming a different wheel.

## What not to change on this machine

- Do not set the image size to 224 or 256.
- Do not switch the default file to WideResNet-50 or a transformer. The separate `configs/wide_resnet50.yaml` is for a larger machine.
- Do not raise DataLoader workers above 0.
- Do not load every category's images into a list.
