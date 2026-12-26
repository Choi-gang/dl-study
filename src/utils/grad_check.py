import numpy as np
def grad_check(cost_fn, theta, analytic_grad, epsilon=1e-7):
    # 입력 cost_fn: theta를 받아 비용(숫자)을 주는 함수
                # theta: (n,), analytic_grad: (n,) 역전파로 구한 기울기
    # 출력 상대 오차: 숫자 하나
    numeric = np.zeros(theta.shape)     # (n,)  직접 잰 기울기
    for i in range(len(theta)):
        plus = theta.copy()
        plus[i] += epsilon      # i번째만 조금 늘림
        minus = theta.copy()
        minus[i] -= epsilon
        numeric[i] = (cost_fn(plus) - cost_fn(minus)) / (2*epsilon)

    diff = np.linalg.norm(numeric - analytic_grad)
    total = np.linalg.norm(numeric) + np.linalg.norm(analytic_grad)
    return diff / total