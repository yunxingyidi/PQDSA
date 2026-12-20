import torch as t

device = "cuda"
t.backends.cuda.matmul.allow_tf32 = False
