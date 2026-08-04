import numpy as np
test_input = np.random.rand(1, 128, 128, 3).astype(np.float32)  # Match your model input shape
np.save("0_input.npy", test_input)  # Must start with number_ prefix
import os
print("File saved at:", os.path.abspath("0_input.npy"))
# Example output: "File saved at: C:\Users\Notebook\Desktop\k230_project\0_input.npy"