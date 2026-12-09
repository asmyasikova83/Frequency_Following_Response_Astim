import numpy as np

N = 300
step = 500
start = 100
if step > N:
    step = N

# Верхняя граница: N + step гарантирует, что мы «дотянемся» до последнего допустимого значения
av = np.arange(start, N + step, step)

# Теперь убираем всё, что больше N (страховка)
#av = av[av < N]

print(av)
print(av - av * 0.1)