# Linear Regression

### Convert df to array
```
    import pandas as pd
    data_array = pd.DataFrame.to_numpy(data)    # <- where data is pandas DataFrame
```
After assigning X and y ensure that both are of type 'float'
```
    X = X.astype('float')
    y = y.astype('float)
```
<br>

### Mean Squared Error Cost Function
![](http://chart.apis.google.com/chart?cht=tx&chl=J(\theta)=\frac{1}{2m}\sum_{i=1}^m\left(h_{\theta}(x^{(i)})-y^{(i)}\right)^2)
```
def computeCost(X, y, theta):
    """
    Vectorized code to compute cost for linear regression
    Computes the cost of using theta as the parameter for linear regression to fit the data points in X and y.
    
    Parameters
    ----------
    X : array_like
        The dataset of shape (m x n+1).
    
    y : array_like
        A vector of shape (m, ) for the values at a given data point.
    
    theta : array_like
        The linear regression parameters. A vector of shape (n+1, )
    
    Returns
    -------
    J : float
        The value of the cost function. 
    """
    m = y.shape[0]      # number of training examples
    
    J = 0

    h = np.dot(X, theta)
    error = h - y

    J += (1/(2*m)) * ((error**2).sum())
    
    return J
```
<br>

### Gradient Descent
_repeat to convergence {_  
![](http://chart.apis.google.com/chart?cht=tx&chl=\theta_j:=\theta_j-\alpha\frac{1}{m}\sum_{i=1}^m\left(h_\theta(x^{(i)})-y^{(i)}\right)x_j^{(i)}) simultaneously update ![](http://chart.apis.google.com/chart?cht=tx&chl=\theta_j) for all j  
_}_

