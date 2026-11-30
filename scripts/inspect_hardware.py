import json

import torch

info = {"torch": torch.__version__, "cuda_runtime": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    info.update(
        name=p.name,
        memory_bytes=p.total_memory,
        capability=list(torch.cuda.get_device_capability()),
        bf16=torch.cuda.is_bf16_supported(),
    )
print(json.dumps(info, indent=2))
