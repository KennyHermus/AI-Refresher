############################## Summary ##############################
# Implement linear regression and logistic regression from scratch using gradient descent
# Compare manual implementation with sklearn implementation
# Compare batch, mini-batch, and stochastic gradient descent
# Conclusions: Batch GD is stable but slow to converge, SGD is fast but noisy, MBGD is a good compromise
#  If run for the same number of epochs, batch is the fastest computationally, followed by MBGD, then SGD
#######################################################################

from abc import ABC, abstractmethod
from typing_extensions import override
import numpy as np
import matplotlib.pyplot as plt
from sklearn import linear_model
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score

# A = np.array([[1,2], [3,4]])
# v = np.array([1,1])
# print(A @ v)

class RegressionGD(ABC):
    def __init__(self):
        pass

    @abstractmethod
    def createData(self):
        pass

    @abstractmethod
    def predict(self):
        pass

    @abstractmethod
    def error(self):
        pass

    @abstractmethod
    def fit(self):
        pass

    @abstractmethod
    def verify(self):
        pass

    @abstractmethod
    def visualize(self):
        pass

    @abstractmethod
    def execute(self):
        pass

# Batch Gradient Descent for Linear Regression
class LinearRegressionGD(RegressionGD):
    def __init__(self, alpha=0.001, epochs=1000):
        self.alpha = alpha
        self.epochs = epochs
        self.type = "GD"
        self.m = 0
        self.b = 0
    
    @override
    def createData(self, numPoints = 100, m = 0):
        X = np.random.normal(0, 10, numPoints)
        noise = np.random.normal(0, 10, numPoints)
        if m == 0:
            m = np.random.randint(0, 10)
        print(f"m = {m}, b={np.mean(noise)}")
        Y = m * X + noise
        self.X, self.Y = X, Y
        self.n = len(X)

    @override
    def predict(self):
        return self.m * self.X + self.b

    # Mean Squared Error
    @override
    def error(self):
        y_hat = self.predict()
        return np.mean((self.Y - y_hat) ** 2)

    @override
    def fit(self, alpha=0.001, epochs=1000):
        for i in range(epochs):
            # Prediction
            y_hat = self.predict()

            # Compute gradients of the cost function (vector in the direction of greatest rate of increase)
            dm = -2/self.n * np.sum(self.X * (self.Y - y_hat))
            db = -2/self.n * np.sum(self.Y - y_hat)

            # Update parameters
            self.m -= alpha * dm
            self.b -= alpha * db

            # Calculate mean squared error and print parameters
            if i % 100 == 0:
                print(f"Epoch {i}, m={self.m:.3f}, b={self.b:.3f}, MSE={self.error():.3f}")

    @override
    def verify(self):
        reshapedX = self.X.reshape(-1, 1)
        reg = linear_model.LinearRegression().fit(reshapedX, self.Y)
        m, b = reg.coef_[0], reg.intercept_
        y_hat = reg.predict(reshapedX)
        mse, r2 = mean_squared_error(self.Y, y_hat), r2_score(self.Y, y_hat)
        print(f"Linear {self.type} Model: y = {self.m:.3f}x + {self.b:.3f}. MSE: {self.error()}, R2: {r2_score(self.Y, self.predict())}")
        print(f"Sklearn Model: y = {m:.3f}x + {b:.3f}. MSE: {mse}, R2: {r2}\n")

    @override
    def visualize(self):
        # Plot data points
        plt.scatter(self.X, self.Y, color="blue", alpha=0.5, label="Random Data")
        plt.xlabel("X")
        plt.ylabel("Y")

        # Plot line of best fit
        y_hat = self.predict()
        plt.plot(self.X, y_hat, color="blue", label="Line of Best Fit")
        plt.title("Linear Regression using Gradient Descent")
        plt.legend()
        plt.show()

    @override
    def execute(self):
        self.fit()
        self.verify()
        self.visualize()

# Batch Gradient Descent for Logistic Regression
class LogisticRegressionGD(RegressionGD):
    def __init__(self, alpha=0.01, epochs=1000):
        self.alpha = alpha
        self.epochs = epochs
        self.type = "GD"
        self.b = 0

    @staticmethod
    def sigmoid(z):
        return 1 / (1 + np.exp(-z))
    
    @override
    def createData(self, n_samples=100, n_features=2, n_classes=2, n_informative=2, n_redundant=0, random_state=0):
        self.X, self.Y = make_classification(n_samples=n_samples, n_features=n_features, 
                           n_classes=n_classes, n_informative=n_informative, 
                           n_redundant=n_redundant, random_state=random_state)
        self.n_samples, self.n_features = self.X.shape
        self.w = np.zeros(n_features)

    @override
    def predict(self, X=None):
        if X is None:
            X = self.X
        z = np.dot(X, self.w) + self.b
        return LogisticRegressionGD.sigmoid(z)
    
    # Mean Binary Cross Entropy
    @override
    def error(self):
        y_hat = self.predict()
        return -1/self.n_samples * np.sum(self.Y * np.log(y_hat) + (1 - self.Y) * np.log(1 - y_hat))

    @override
    def fit(self, alpha=0.01, epochs=1000):
        for i in range(epochs):
            # Prediction
            y_hat = self.predict()

            # Compute gradients (vector in the direction of greatest rate of increase)
            dw = 1/self.n_samples * np.dot(self.X.T, (y_hat - self.Y))
            db = 1/self.n_samples * np.sum(y_hat - self.Y)

            # Update parameters
            self.w -= alpha * dw
            self.b -= alpha * db

            # Calculate mean (normalized) binary cross entropy (use since it is provides better gradients) and print parameters
            if i % 100 == 0:
                print(f"Epoch {i}, w={self.w}, b={self.b:.3f}, loss={self.error():.3f}")

    def classify(self):
        return np.where(self.predict() >= 0.5, 1, 0)
    
    @override
    def verify(self):
        reg = LogisticRegression().fit(self.X, self.Y)
        w, b = reg.coef_[0], reg.intercept_[0]
        y_hat = reg.predict(self.X)
        print(f"Logistic {self.type} Model: z = {self.w}x + {self.b:.3f}. Accuracy = {np.mean(self.classify() == self.Y)}")
        print(f"Sklearn Model: z = {w}x + {b:.3f}. Accuracy = {np.mean(y_hat == self.Y)}\n")

    # Plot decision boundary
    @override
    def visualize(self):
        # Plot data points
        plt.scatter(self.X[:, 0], self.X[:, 1], c=self.Y, cmap='bwr', edgecolor='k')

        # Create meshgrid for decision surface
        x_min, x_max = self.X[:, 0].min() - 1, self.X[:, 0].max() + 1
        y_min, y_max = self.X[:, 1].min() - 1, self.X[:, 1].max() + 1
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))

        # Flatten the grid and combine into coordinate pairs
        grid = np.c_[xx.ravel(), yy.ravel()]

        # Predict probabilities over the grid
        Z = self.predict(grid)
        Z = Z.reshape(xx.shape)

        # Plot decision boundary (prob = 0.5)
        plt.contour(xx, yy, Z, levels=[0.5], linewidths=2, colors="black")
        plt.xlabel("Feature 1")
        plt.ylabel("Feature 2")
        plt.title(f"Logistic Regression {self.type} Decision Boundary")
        plt.show()

    @override
    def execute(self):
        self.fit()
        self.verify()
        self.visualize()

# Mini-Batch Gradient Descent for Logistic Regression
class LogisticRegressionMBGD(LogisticRegressionGD):
    def __init__(self, batch_size=20, alpha=0.01, epochs=1000):
        super().__init__(alpha, epochs)
        self.type = "MBGD"
        self.batch_size = batch_size
    
    @override
    def fit(self, alpha=0.01, epochs=1000):
        for epoch in range(epochs):
            indices = np.random.permutation(self.n_samples)
            shuffledX = self.X[indices]
            shuffledY = self.Y[indices]

            for start in range(0, self.n_samples, self.batch_size):
                end = start + self.batch_size
                xb = shuffledX[start:end]
                yb = shuffledY[start:end]
                
                # Prediction
                y_hat = self.predict(xb)
                
                # Compute gradients
                dw = 1/len(yb) * np.dot(xb.T, (y_hat - yb))
                db = 1/len(yb) * np.sum(y_hat - yb)
                
                # Update parameters
                self.w -= alpha * dw
                self.b -= alpha * db
            
            if epoch % 100 == 0:
                print(f"Epoch {epoch}, w={self.w}, b={self.b:.3f}, loss={self.error():.3f}")

# Stochastic Gradient Descent for Logistic Regression
class LogisticRegressionSGD(LogisticRegressionGD):
    def __init__(self, alpha=0.01, epochs=1000):
        super().__init__(alpha, epochs)
        self.type = "SGD"
    
    @override
    def fit(self, alpha=0.01, epochs=1000):        
        for epoch in range(epochs):
            indices = np.random.permutation(self.n_samples)
            shuffledX = self.X[indices]
            shuffledY = self.Y[indices]

            for i in range(self.n_samples):
                xi = shuffledX[i]
                yi = shuffledY[i]
                
                # Prediction
                y_hat = self.predict(xi.reshape(1, -1))[0]
                
                # Compute gradients
                dw = (y_hat - yi) * xi
                db = y_hat - yi
                
                # Update parameters
                self.w -= alpha * dw
                self.b -= alpha * db
            
            if epoch % 100 == 0:
                print(f"Epoch {epoch}, w={self.w}, b={self.b:.3f}, loss={self.error():.3f}")

# Test batch gradient descent for linear regression
linReg = LinearRegressionGD()
linReg.createData()
linReg.execute()

# Compare batch, mini-batch, and stochastic gradient descent for logistic regression
# Batch Gradient Descent
logRegGD = LogisticRegressionGD()
logRegGD.createData()
logRegGD.execute()

# Mini-Batch Gradient Descent
logRegMBGD = LogisticRegressionMBGD()
logRegMBGD.createData()
logRegMBGD.execute()

# Stochastic Gradient Descent
logRegSGD = LogisticRegressionSGD()
logRegSGD.createData()
logRegSGD.execute()