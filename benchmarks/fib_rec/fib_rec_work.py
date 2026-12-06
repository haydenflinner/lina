TARGET = 30
REPEAT = 20

calls = 0

def fib(n):
    global calls
    calls += 1
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

result = 0
for _ in range(REPEAT):
    result += fib(TARGET)
print(f"{result},{calls}")
