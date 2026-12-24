import time
import numpy as np
import matplotlib.pyplot as plt
np.random.seed(0)



# ========================== 문제 1. 벡터화 속도 비교 ========================== #
x = np.random.rand(1000000)
y = np.random.rand(1000000)

# 방법 1: for 반복문 사용
start = time.time()

total = 0
for i in range(len(x)):
    total += x[i] * y[i]
    # x와 y를 한 원소씩 곱해서 더하기
loop_time = time.time() - start 


# 방법 2: np.dot
start = time.time()

dot = np.dot(x, y)
# 한 줄로 내적 구하기
dot_time = time.time() - start 

print("for 루프 :", total, "/", loop_time, "초")
print("np.dot   :", dot, "/", dot_time, "초")
print("배수     :", loop_time / dot_time)
print("비교     :", np.isclose(total, dot))



# ========================== 문제 2. 브로드캐스팅 ========================== #
A = np.random.rand(3, 4)
B = A / A.sum(axis=0)

print("A의 열 합 shape :", A.sum(axis=0).shape)
print("B의 열 합       :", B.sum(axis=0))


# ========================== 문제 3. rank-1 배열 ========================== #
a = np.random.randn(5)
b = np.random.randn(5, 1)

print("a.shape          :", a.shape)
print("a.T.shape        :", a.T.shape)
print("np.dot(a, a.T)   :", np.dot(a, a.T))
print()
print("b.shape          :", b.shape)
print("b.T.shape        :", b.T.shape)
print("np.dot(b, b.T)   :", np.dot(b, b.T))


# ========================== 문제 4. ReLU로 곡선 만들가 ========================== #
def relu(z):
    return np.maximum(0,z)      # 음수는 0, 양수는 그대로 return

x = np.linspace(-5, 5, 200)

# 4-1. ReLU 1개
plt.figure()
plt.plot(x, relu(x))
plt.title("relu(x)")
plt.grid(True)
plt.savefig("images/relu_1.png")
plt.close()
# figure(새 그림) -> plot(선) -> savefig(저장) -> close(닫기)

# 4-2. ReLU 3개
plt.figure()
plt.plot(x, relu(1*x + 2), label="relu(x+2)")
plt.plot(x, relu(1*x - 1), label="relu(x-1)")
plt.plot(x, relu(-2*x + 3), label="relu(-2x+3)")
plt.legend()
plt.grid(True)
plt.savefig("images/relu_3_each.png")
plt.close()

# 4-3. ReLU 3개를 계수를 곱해 더하기
coefs = [(1, -2, 0.5), (1, 1, 1), (1, 0, 0.5)]

plt.figure(figsize=(15,4))
for i, (c1, c2, c3) in enumerate(coefs):
    y = c1*relu(1*x + 2) + c2*relu(1*x - 1) + c3*relu(-2*x + 3)

    plt.subplot(1, len(coefs), i + 1)
    plt.plot(x, y)
    plt.title(f"c = {c1}, {c2}, {c3}")
    plt.grid(True)
plt.savefig("images/relu_3.png")
plt.close()
'''c1, c2, c3 = 1, -2, 0.5
y = c1*relu(1*x + 2) + c2*relu(1*x - 1) + c3*relu(-2*x + 3)

plt.figure()
plt.plot(x, y)
plt.title(f"c = {c1}, {c2}, {c3}")
plt.grid(True)
plt.savefig("images/relu_3.png")
plt.close()'''

# 4-4. ReLU 10개, 50개 더하기
for n in [10, 50]:
    w = np.random.randn(n)
    b = np.random.uniform(-5, 5, n)
    c = np.random.randn(n)

    y = np.zeros(len(x))        
    y_lin = np.zeros(len(x))
    for i in range(n):
        y += c[i] * relu(w[i]*x + b[i])
        y_lin += c[i] * (w[i]*x + b[i])

    # 4-4. ReLU 있음
    plt.figure()
    plt.plot(x, y)
    plt.title(f"sum of {n} ReLUs")
    plt.grid(True)
    plt.savefig(f"images/relu_{n}.png")
    plt.close()

    # 4-5. ReLU 없음
    plt.figure()
    plt.plot(x, y_lin)
    plt.title(f"sum of {n} lines (no ReLU)")
    plt.grid(True)
    plt.savefig(f"images/linear_{n}.png")
    plt.close()

