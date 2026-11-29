import torch
from Model import SeqCNN, vocab_from_file, MAX_SEQ_LEN
import coremltools as ct
import numpy as np

# from executorch.exir import EdgeCompileConfig, to_edge
# from torch.export import export

NUM_CLASSES = 6

# --- Load model and weights ---
vocab_dict = vocab_from_file("vocab.txt")  # Load vocab ids
model = SeqCNN(vocab_size=len(vocab_dict), num_classes=NUM_CLASSES).to("mps").eval()

state_dict = torch.load('Prot-FNC.pt')
model.load_state_dict(state_dict)
model.model.append(torch.nn.Sigmoid())

"""
 Convert PyTorch model to Core ML format for inference on Apple devices.
"""

# --- Trace the Model ---
model.eval()
example_input = np.random.randint(1, len(vocab_dict), (1, MAX_SEQ_LEN), dtype=np.int64)
example_input = torch.tensor(example_input).to("mps")
trace = torch.jit.trace(model, example_input)

# --- Convert the Trace ---
core_model = ct.convert(
    trace,
    source="pytorch",
    convert_to="mlprogram",
    inputs=[ct.TensorType(name="input_ids", shape=ct.Shape(shape=(1, MAX_SEQ_LEN)), dtype=np.int32)],
    outputs=[ct.TensorType(name="probabilities", dtype=np.float32)],
    compute_precision=ct.precision.FLOAT16)

core_model.input_description["input_ids"] = f"Integer IDs for AAs, i.e., 1-{len(vocab_dict)}. Pad with 0."
core_model.output_description["probabilities"] = "Probabilities for predicted labels (refer to 'validation.txt')."

core_model.save('Prot_FNC.mlpackage')

# --- Compare PyTorch and CoreML Model ---
pt_output = model(example_input).detach().cpu()
example_input = example_input.detach().cpu()
core_output = core_model.predict({"input_ids": example_input.type(torch.int32)})
core_output = core_output.get("probabilities")

relTolerance = 5e-02
absTolerance = 1e-02
np.testing.assert_allclose(pt_output, core_output, relTolerance, absTolerance)
print("\nCongrats on the new Core ML model!\n")


"""
 Convert PyTorch model to ExecuTorch format for inference on RP2350 devices.
"""

# # --- Export Torch model and convert to ExecuTorch ---
# model.half().to("cpu").eval()
# with torch.no_grad():
#     exported_program = export(model, (example_input,))
#
# edge_config = EdgeCompileConfig(_check_ir_validity=False)
# edge_manager = to_edge(exported_program, compile_config=edge_config)
# et_program = edge_manager.to_executorch()
#
# # Find planned size for activation buffer
# execution_plan = et_program.executorch_program.execution_plan[0]
#
# # --- Write binary to .pte file ---
# with open("Prot-FNC.pte", "wb") as f:
#     f.write(et_program.buffer)
# model_size_kb = len(et_program.buffer) / 1024
# print("\nCongrats on the new ExecuTorch model!")
# print(f"Model size: {model_size_kb:.1f} KB")
# print(f"Planned Activation Buffer: {execution_plan.non_const_buffer_sizes[1] / 1024} KB")


