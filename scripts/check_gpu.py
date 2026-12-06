"""P0.6: verify the local GPU can train at the planned settings (U-Net, 512px, batch 4, AMP)."""

import sys
import time


def main(img_size: int = 512, batch: int = 4, steps: int = 5) -> int:
    try:
        import torch
    except ImportError:
        print("PyTorch is not installed. Install the CUDA build from https://pytorch.org first.")
        return 1

    print(f"torch {torch.__version__} | built for CUDA: {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("CUDA is NOT available.")
        print("- Run `nvidia-smi` to check the driver.")
        print("- Make sure you installed the CUDA build of PyTorch, not the CPU build.")
        return 1

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} | VRAM: {props.total_memory / 1024**3:.1f} GB")

    try:
        import segmentation_models_pytorch as smp

        model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=3)
        name = "U-Net/ResNet34"
    except ImportError:
        model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 32, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(32, 3, 3, padding=1),
        )
        name = "tiny conv net (segmentation_models_pytorch not installed)"

    device = torch.device("cuda")
    model = model.to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda") if hasattr(torch, "amp") else None
    x = torch.randn(batch, 3, img_size, img_size, device=device).contiguous(
        memory_format=torch.channels_last
    )
    y = torch.randint(0, 3, (batch, img_size, img_size), device=device)
    loss_fn = torch.nn.CrossEntropyLoss()

    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(steps):
        torch.cuda.synchronize()
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = loss_fn(model(x), y)
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        times.append(time.time() - t0)

    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f"Model: {name} | img {img_size} | batch {batch} | AMP on")
    print(f"Peak VRAM: {peak:.2f} GB | avg step: {sum(times[1:]) / max(1, len(times) - 1):.2f} s")
    message = (
        "OK: GPU training works." if peak < props.total_memory / 1024**3 else "Too close to limit."
    )

    print(message)
    return 0


if __name__ == "__main__":
    sys.exit(main())
