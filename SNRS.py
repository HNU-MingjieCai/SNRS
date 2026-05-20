'''
Feng Xu, Mingjie Cai, Qingguo Li, Haichao Wang, Hamido Fujita:
Shared neighbors rough set model and neighborhood classifiers.
Expert Syst. Appl. 244: 122965 (2024)
'''
import time
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from sklearn.metrics import pairwise_distances

def generateNeighborByRadius(disMatrix: np.ndarray, radius: float) -> list[np.ndarray]:
    '''
    :param disMatrix: 距离矩阵
    :param radius:  用来生成邻域的半径
    :return:  字典 键:对象索引 值:该对象所生成邻域中的对象
    '''
    n, _ = disMatrix.shape
    neighbors = [np.array([]) for i in range(n)]
    for i in range(n):
        neighbors[i] = np.where(disMatrix[i, :] < radius)[0]
    return neighbors

def generateNeighborByKnearest2(X:np.ndarray, k: int) -> list[np.ndarray]:
    n, _ = X.shape
    nbrs_sklearn = NearestNeighbors(n_neighbors=k + 1, algorithm='brute').fit(X)
    distances, neighbors = nbrs_sklearn.kneighbors(X)
    return neighbors

def generateNeighborByFuseInformation(X: np.ndarray, partIdx: list[int], cols: list, k: int, mode:str, parameter):
    '''
    neighborhood of fusing neighborhood information
    :param X:
    :param partIdx:
    :param cols:
    :param k:
    :param radius:
    :return:
    '''
    sampelNum, _ = X.shape
    if mode == "KNN":
        oriNeighborhood = generateNeighborByKnearest2(X[:, cols], parameter) # 这里需要将传入的radius换一下换成k值
    elif mode == "NEI":
        disMatrix = pairwise_distances(X[:, cols], metric='euclidean')
        oriNeighborhood = generateNeighborByRadius(disMatrix, parameter)

    n = len(partIdx)
    neighborhood = [np.array([]) for i in range(n)]
    for i in range(n):
        curNeighborhood = oriNeighborhood[partIdx[i]]
        intersectSampleNum = np.array([0 for _ in range(sampelNum)])
        for j in range(len(oriNeighborhood)):
            intersectSampleNum[j] = len(np.intersect1d(curNeighborhood, oriNeighborhood[j]))
        neighborhood[i] = intersectSampleNum.argsort()[-k:]  # 取前k个数量最多的
    return neighborhood

def checkSampleInPos(neighbor: np.ndarray, decClasses: list[np.ndarray]) -> bool:
    '''
    :param neighbor: 某一个样本的邻域
    :param decClasses: 所有的决策类
    :return: 如果该样本的邻域完全落在一个决策类里面 说明该样本属于正域 返回True 否则返回false
    '''
    for decClass in decClasses:
        if np.all(np.in1d(neighbor, decClass)):
            return True
    return False
def generateDecisionClasses(Y: np.ndarray) -> list[np.ndarray]:
    '''
    :param Y: 数据集决策属性那一列
    :return:  U/D
    '''
    U_D = []
    lables = np.unique(Y)
    for lable in lables:
        U_D.append(np.where(Y == lable)[0])
    return U_D
def reductionUseFuseInformation(X: np.ndarray, Y: np.ndarray, k: int, mode:str, parameter, thelta: float = 0.01):
    '''
    :param X:
    :param Y:
    :param k: 相交之后取前k个作为其邻域
    :param mode: 是使用KNN邻域还是NEI邻域
    :param parameter: K近邻的参数 或者 邻域粗糙集的参数
    :param thelta: 终止条件
    :return:
    '''
    sampelNum, attrNum = X.shape
    decClasses = generateDecisionClasses(Y)

    allAttr = set(range(attrNum))
    red = set()
    U = set(range(sampelNum))
    V = U  # 使得论域不断缩减

    start_time = time.time()  # 程序开始时间
    finalPos = 0
    while True:  # 每次进入循环尝试选择一个最优价值的属性
        curScore = 0
        selectedAttr = 0
        curPos = set()

        candidateAttrSet = allAttr - red  # 备选属性集合
        for a in candidateAttrSet:
            pos = set()
            partIdx = sorted(list(V))

            neighbors = generateNeighborByFuseInformation(X, partIdx, list(red | set([a])), k, mode, parameter)

            for i in range(len(partIdx)):
                if checkSampleInPos(neighbors[i], decClasses):
                    pos.add(partIdx[i])

            tmpScore = len(pos)
            if tmpScore > curScore:
                curScore = tmpScore
                selectedAttr = a
                curPos = pos

        if curScore / sampelNum <= thelta:
            break
        finalPos += len(curPos)
        red.add(selectedAttr)
        V = V - curPos
    end_time = time.time()
    run_time_sec = end_time - start_time
    return red, finalPos/sampelNum, run_time_sec


if __name__ == "__main__":
    path = './wine.csv'
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    X = data[:, :-1]
    sampelNum, attrNum = X.shape
    X = MinMaxScaler().fit_transform(X)
    Y = data[:, -1]
    red = reductionUseFuseInformation(X, Y, 3, "KNN", 3)
    # red = reductionUseFuseInformation(X, Y, 3, "NEI", 0.04)
    print(red)
