from pathlib import Path
import onnxruntime as ort

model_path = Path("models/pretrained/mars/model.onnx")

if not model_path.exists():
    raise FileNotFoundError(model_path)

print("Model size:", round(model_path.stat().st_size / (1024**3), 2), "GB")
print("Loading MARS ONNX model...")

options = ort.SessionOptions()
options.intra_op_num_threads = 2
options.inter_op_num_threads = 1
options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
options.enable_cpu_mem_arena = False
options.enable_mem_pattern = False

session = ort.InferenceSession(
    str(model_path),
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

print("\nMODEL LOADED SUCCESSFULLY")

print("\nINPUTS:")
for item in session.get_inputs():
    print(item.name, item.shape, item.type)

print("\nOUTPUTS:")
for item in session.get_outputs():
    print(item.name, item.shape, item.type)

print("\nMODEL METADATA:")
print(session.get_modelmeta().custom_metadata_map)