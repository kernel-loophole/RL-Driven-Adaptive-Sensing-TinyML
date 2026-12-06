"""
Post-Training INT8 Quantization & C-Array Header Export for STM32L4 / TFLite Micro.
Quantizes PyTorch models (Tier-1 AE, Tier-2 CNN, and RL Policy) to symmetric INT8,
computes Flash/SRAM footprints, and emits C header files for CMSIS-NN deployment.
"""

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


def quantize_tensor_int8(tensor: np.ndarray) -> Tuple[np.ndarray, float]:
    """Symmetric per-tensor INT8 quantization."""
    max_abs = float(np.max(np.abs(tensor)))
    scale = max(max_abs / 127.0, 1e-9)
    q = np.clip(np.round(tensor / scale), -127, 127).astype(np.int8)
    return q, scale


def quantize_state_dict(model: nn.Module) -> Dict[str, Tuple[np.ndarray, float]]:
    """Quantizes all floating-point parameters in a PyTorch module to INT8."""
    q_dict: Dict[str, Tuple[np.ndarray, float]] = {}
    for name, param in model.named_parameters():
        arr = param.detach().cpu().numpy()
        q_dict[name] = quantize_tensor_int8(arr)
    return q_dict


def export_c_header(model: nn.Module, model_name: str, out_path: Path) -> Dict[str, float]:
    """
    Exports quantized INT8 weights and scale factors as a C header file (.h)
    for ARM Cortex-M4 / TFLite Micro deployment.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    q_dict = quantize_state_dict(model)

    fp32_bytes = sum(p.numel() * 4 for p in model.parameters())
    int8_bytes = sum(q.nbytes + 4 for q, _ in q_dict.values())

    guard = f"{model_name.upper()}_WEIGHTS_H"
    lines = [
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <stdint.h>",
        "",
        f"// Auto-generated INT8 quantized weights for {model_name}",
        f"// FP32 size: {fp32_bytes} B -> INT8 size: {int8_bytes} B",
        "",
    ]

    for pname, (q_arr, scale) in q_dict.items():
        c_name = f"{model_name}_{pname.replace('.', '_')}"
        flat = q_arr.flatten()
        lines.append(f"static const float {c_name}_scale = {scale:.8e}f;")
        lines.append(f"static const int8_t {c_name}[{len(flat)}] = {{")
        for i in range(0, len(flat), 16):
            chunk = ", ".join(str(int(v)) for v in flat[i : i + 16])
            comma = "," if (i + 16 < len(flat)) else ""
            lines.append(f"    {chunk}{comma}")
        lines.append("};")
        lines.append("")

    lines.append(f"#endif // {guard}")
    out_path.write_text("\n".join(lines))

    return {
        "fp32_bytes": float(fp32_bytes),
        "int8_bytes": float(int8_bytes),
        "int8_kb": float(int8_bytes) / 1024.0,
        "compression_ratio": float(fp32_bytes) / max(1, int8_bytes),
    }


def try_export_tflite_flatbuffer(model: nn.Module, sample_input: torch.Tensor, out_tflite: Path) -> bool:
    """
    Optional FlatBuffer .tflite export if tensorflow/ai_edge_litert is installed.
    Returns True if exported, False otherwise.
    """
    try:
        import tensorflow as tf  # type: ignore  # noqa: F401
        # Placeholder hook when TF/ai_edge_litert converter is available in environment
        return False
    except ImportError:
        return False
