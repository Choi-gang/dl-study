import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# ========================== 1. 데이터 준비 ========================== #
digits = load_digits()
mask = (digits.target == 0) | (digits.target == 1)
X, y = digits.data[mask], digits.target[mask]        # (360, 64), (360,)

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=0, stratify=y)

X_train = X_tr.T / 16.0        # (64, 288)
X_test  = X_te.T / 16.0        # (64, 72)
Y_train = y_tr.reshape(1, -1)  # (1, 288)
Y_test  = y_te.reshape(1, -1)  # (1, 72)

print("X_train.shape    :", X_train.shape)
print("Y_train_shape    :", Y_train.shape)
print("최솟값, 최댓값   :", X_train.min(), X_train.max())
print("라벨 종류        :", np.unique(Y_train))

# 이미지를 눈으로 보기
# 각 클래스에서 5장씩 그려서 라벨 확인
plt.figure(figsize=(10, 4))
for label in [0, 1]:
    idx = np.where(Y_train[0] == label)[0][:5]      # 라벨이 label인 이미지 번호 앞에서 5개
    for j, i in enumerate(idx):
        img = X_train[:, i].reshape((8), (8))        # i번재 이미지 한 장을 정사각형으로
        plt.subplot(2, 5, label*5 + j + 1)
        plt.imshow(img, cmap="gray")
        plt.title(f"label = {Y_train[0, i]}")
        plt.axis("off")
plt.savefig("images/samples.png")
plt.close()


# ========================== 2. 함수 ========================== #

''' # RuntimeWarning: overflow encountered in exp 경고
def sigmoid(z):
    return 1/(1+np.exp(-z))
'''

def sigmoid(z):
    # 입력: 아무 shape
    # 출력: z와 같은 shape, 0~1 사이 값  
    e = np.exp(-np.abs(z))  # 지수가 항상 0이하 -> overflow X
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e)) 
    # z가 음수: 원래 식의 분자분모에 exp (-abs(z)) 곱하면 e / (1 + e) 됨
    # 기존 sigmoid함수에서는 z<0 일때 절댓값이 크면 overflow 경고 발생

# 확인
print("sigmoid(0)               :", sigmoid(0))
print("sigmoid([-2, 0, 2])      :", sigmoid(np.array([-2, 0, 2])))
print("sigmoid([-1000, 0, 1000]):", sigmoid(np.array([-1000, 0, 1000])))

def initialize(dim):
    # 입력 dim: 특징 수
    # 출력 w: (dim, 1), b: 숫자 하나
    w = np.zeros((dim,1))
    b = 0.0
    return w, b

w, b = initialize(X_train.shape[0])
print("w.shape, b               :", w.shape, b)

def propagate(w, b, X, Y):
    # 입력 w: (n, 1), b: 숫자 하나, X: (n, m), Y: (1, m)
    # 출력 grads: dw (n, 1), db 숫자 하나 / cost: 숫자 하나
    m = X.shape[1]  # 이미지 수

    # 순전파
    z = np.dot(w.T, X) + b
    a = sigmoid(z)
    cost = -np.sum(Y * np.log(a) + (1 - Y) * np.log(1 - a)) / m

    # 역전파
    dz = a - Y              # 이미지마다 예측 - 정답 => 얼마나 틀렸는지
    dw = np.dot(X, dz.T)/m  # 픽셀마다, 이 픽셀이 틀림에 얼마나 관여했는지
    db = np.sum(dz)/m       # dz의 평균 => 전체적으로 높은지, 낮은지

    grads = {"dw": dw, "db": db}
    return grads, cost

grads, cost = propagate(w, b, X_train, Y_train)
print("처음 cost                :", cost)
print("dw.shape, db             :", grads["dw"].shape, grads["db"])

# w, b 둘다 0 -> sigmoid(0) = 0.5 -> -log(0.5) = 0.6931


# ========================== 3. 기울기 검증 ========================== #
import sys
sys.path.append("../../utils")          # utils 폴더의 파일을 불러올 수 있게
from grad_check import grad_check

def flatten(w, b):
    # 입력 w: (n, 1), b: 숫자 하나 / 출력: (n+1,)
    return np.append(w.reshape(-1), b)

def unflatten(theta):
    # 입력 theta: (n+1,) / 출력 w: (n, 1), b: 숫자 하나
    return theta[:-1].reshape(-1, 1), theta[-1]

CHECK_GRAD = False       # 검증이 끝나면 False로
if CHECK_GRAD:
    X_s, Y_s = X_train[:, :10], Y_train[:, :10]     # 이미지 10장만
    np.random.seed(0)
    w_s, b_s = np.random.randn(64, 1), 0.5          # 아무 위치에서나 맞아야 함

    def cost_fn(theta):
        w_, b_ = unflatten(theta)
        return propagate(w_, b_, X_s, Y_s)[1]       # [1]은 cost

    grads_s, _ = propagate(w_s, b_s, X_s, Y_s)
    error = grad_check(cost_fn, flatten(w_s, b_s), flatten(grads_s["dw"], grads_s["db"]))
    print("기울기 검증 상대 오차    :", error, "통과" if error < 1e-7 else "실패")

# ========================== 4. 학습 ========================== #
def optimize(w, b, X, Y, num_iterations, learning_rate, record_every=100):
    # 입력 w: (n, 1), b: 숫자 하나, X: (n, m), Y: (1, m)
    # 출력 params: 학습된 w, b / grads: 마지막 기울기 / costs: 비용 리스트
    costs = []
    for i in range(num_iterations):
        grads, cost = propagate(w, b, X, Y)
        w = w - learning_rate*grads["dw"]
        b = b - learning_rate*grads["db"]
        if i % record_every == 0:       # 100회마다 비용 기록
            costs.append(cost)
    params = {"w": w, "b": b}
    return params, grads, costs

def predict(w, b, X):
    # 입력 w: (n, 1), b: 숫자 하나, X: (n, m) / 출력: (1, m), 0 또는 1
    z = np.dot(w.T, X) + b
    a = sigmoid(z)
    return (a > 0.5).astype(int)      # True/False를 1/0으로

def model(X_train, Y_train, X_test, Y_test,
          num_iterations=2000, learning_rate=0.5, record_every=100):
    # 입력 X: (n, m), Y: (1, m) / 출력: 결과를 모은 dict
    w, b = initialize(X_train.shape[0])
    params, grads, costs = optimize(w, b, X_train, Y_train,
                                    num_iterations, learning_rate, record_every)
    w, b = params["w"], params["b"]
    train_acc = np.mean(predict(w, b, X_train) == Y_train) * 100
    test_acc  = np.mean(predict(w, b, X_test) == Y_test) * 100
    return {"w": w, "b": b, "costs": costs,
            "train_acc": train_acc, "test_acc": test_acc}

result = model(X_train, Y_train, X_test, Y_test)
print("비용 처음 -> 끝          :", result["costs"][0], "->", result["costs"][-1])
print("비용이 계속 줄었음       :", np.all(np.diff(result["costs"]) < 0))
print("학습 / 시험 정확도       :", result["train_acc"], "/", result["test_acc"])

plt.figure()
plt.plot(np.arange(len(result["costs"])) * 100, result["costs"])
plt.xlabel("iteration")
plt.ylabel("cost")
plt.title("0 vs 1, learning rate = 0.5")
plt.grid(True)
plt.savefig("images/cost_01.png")
plt.close()

# ========================== 5. 실험 A: 짝수 vs 홀수 ========================== #
X2, y2 = digits.data, digits.target % 2             # 짝수 0, 홀수 1

X2_tr, X2_te, y2_tr, y2_te = train_test_split(
    X2, y2, test_size=0.2, random_state=0, stratify=y2)

X2_train = X2_tr.T / 16.0         # (64, 1437)
X2_test  = X2_te.T / 16.0         # (64, 360)
Y2_train = y2_tr.reshape(1, -1)   # (1, 1437)
Y2_test  = y2_te.reshape(1, -1)   # (1, 360)

result2 = model(X2_train, Y2_train, X2_test, Y2_test)
print("[실험 A] shape           :", X2_train.shape, X2_test.shape)
print("[실험 A] 0/1   학습, 시험:", result["train_acc"], result["test_acc"])
print("[실험 A] 짝/홀 학습, 시험:", result2["train_acc"], result2["test_acc"])

# ========================== 6. 실험 B: 학습률 ========================== #
rates = [5, 0.5, 0.05, 0.005]
datasets = [("0 vs 1", X_train, Y_train, X_test, Y_test, "images/lr_01.png"),
            ("even vs odd", X2_train, Y2_train, X2_test, Y2_test, "images/lr_parity.png")]

for name, Xa, Ya, Xb, Yb, path in datasets:
    plt.figure()
    for lr in rates:
        r = model(Xa, Ya, Xb, Yb, learning_rate=lr, record_every=1)   # 매 반복 기록
        plt.plot(r["costs"], label=f"lr = {lr}")
        print(f"[실험 B] {name}, lr = {lr}: 마지막 비용 {r['costs'][-1]:.4f}, "
              f"학습 {r['train_acc']:.1f}, 시험 {r['test_acc']:.1f}")
    plt.xlabel("iteration")
    plt.ylabel("cost")
    plt.title(name)
    plt.legend()
    plt.grid(True)
    plt.savefig(path)
    plt.close()

# ========================== 7. 실험 C: 틀린 사례 ========================== #
# 그림 제목에 원래 숫자(0~9)도 쓰려고, 같은 방법으로 나눔
digit_te = train_test_split(digits.target, test_size=0.2, random_state=0, stratify=y2)[1]   # (360,)

w2, b2 = result2["w"], result2["b"]
prob = sigmoid(np.dot(w2.T, X2_test) + b2)      # (1, 360), 홀수일 확률
pred = predict(w2, b2, X2_test)                 # (1, 360), 0 또는 1

wrong = np.where(pred[0] != Y2_test[0])[0]   # 틀린 이미지 번호
conf  = np.abs(prob[0, wrong] - 0.5)            # 0.5에서 멀수록 자신 있음
top5  = wrong[np.argsort(-conf)[:5]]            # 가장 자신 있게 틀린 5장
print("[실험 C] 틀린 개수       :", len(wrong), "/", Y2_test.shape[1])

names = ["even", "odd"]
plt.figure(figsize=(12, 3.5))
for j, i in enumerate(top5):
    plt.subplot(1, 5, j + 1)
    plt.imshow(X2_test[:, i].reshape(8, 8), cmap="gray")
    plt.title(f"digit {digit_te[i]}\ntrue: {names[Y2_test[0, i]]}, pred: {names[pred[0, i]]}\nP(odd) = {prob[0, i]:.2f}")
    plt.axis("off")
plt.tight_layout()
plt.savefig("images/wrong_5.png")
plt.close()