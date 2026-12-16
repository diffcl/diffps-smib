import json

M0, D0 = 0.1, 0.01


def load_final(path):
    d = json.load(open(path))
    M, D = d['M_hist'][-1], d['D_hist'][-1]
    return {'M': M, 'D': D, 'err_M': abs(M - M0) / M0, 'err_D': abs(D - D0) / D0}
