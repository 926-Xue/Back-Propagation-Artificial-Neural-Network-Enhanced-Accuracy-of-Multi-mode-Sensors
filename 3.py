import numpy as np

def sigmoid(x):
  # Sigmoid 激活函数: f(x) = 1 / (1 + e^(-x))
  return 1 / (1 + np.exp(-x))
  
 
  

def deriv_sigmoid(x):
  # Sigmoid 的导数: f'(x) = f(x) * (1 - f(x))

  fx = sigmoid(x)
  return fx * (1 - fx)
 
 
def mse_loss(y_true, y_pred):
  # y_true and y_pred 都是等长度的 numpy 数组.
  return ((y_true - y_pred) ** 2).mean()

## 准确性计算，阈值设置为误差小于5%，相关材料见https://blog.csdn.net/hfutdog/article/details/88085878
def mse_accuacy(y_true, y_pred):
  n = 0
  Accuacy = abs(y_pred/y_true-1)
  for i in Accuacy[:]:
    if i < 0.05:
      n = n + 1
  return n/18
      
    



class OurNeuralNetwork:
  '''
  神经网络:
    - 1 个隐藏层，2 个神经元 (h1, h2)
    - 1 个输出层，1 个神经元 (o1)
  '''
  def __init__(self):
    # 权重（weights）初始化赋值，采用随机赋值
    self.w111 = np.random.normal()
    self.w112 = np.random.normal()
    self.w113 = np.random.normal()
    self.w121 = np.random.normal()
    self.w122 = np.random.normal()
    self.w123 = np.random.normal()
    self.w131 = np.random.normal()
    self.w132 = np.random.normal()
    self.w133 = np.random.normal()
    self.w211 = np.random.normal()
    self.w212 = np.random.normal()
    self.w213 = np.random.normal()
    self.w221 = np.random.normal()
    self.w222 = np.random.normal()
    self.w223 = np.random.normal()
    self.w231 = np.random.normal()
    self.w232 = np.random.normal()
    self.w233 = np.random.normal()
    self.w1 = np.random.normal()
    self.w2 = np.random.normal()
    self.w3 = np.random.normal()
  
    # 偏移量（biases）初始化
    self.b11 = np.random.normal()
    self.b12 = np.random.normal()
    self.b13 = np.random.normal()
    self.b21 = np.random.normal()
    self.b22 = np.random.normal()
    self.b23 = np.random.normal()
    self.b1 = np.random.normal()



  def feedforward(self, x):
    # x 是有 3个元素的 numpy 数组.
    h11 = sigmoid(self.w111 * x[0] + self.w112 * x[1] + self.w113 * x[2] + self.b11)
    h12 = sigmoid(self.w121 * x[0] + self.w122 * x[1] + self.w123 * x[2] + self.b12)
    h13 = sigmoid(self.w131 * x[0] + self.w132 * x[1] + self.w133 * x[2] + self.b13)
    h21 = sigmoid(self.w211 * h11 + self.w212 * h12 + self.w213 * h13 + self.b21)
    h22 = sigmoid(self.w221 * h11 + self.w222 * h12 + self.w223 * h13 + self.b22)
    h23 = sigmoid(self.w231 * h11 + self.w232 * h12 + self.w233 * h13 + self.b23)
    o1 = sigmoid(self.w1 * h21 + self.w2 * h22 + + self.w3 * h23 + self.b1)
    return o1

  def train(self, data, all_y_trues):
    '''
    - 数据集是 (n x 3) 的 numpy 数组, n = 数据集中的样本数.
    - all_y_trues 是有 n 个元素的 numpy 数组.
      all_y_trues 中的元素与数据集一一对应.
    '''
    learn_rate_1 = 0.9
    learn_rate_2 = 0.9
    learn_rate_o = 0.9#学习率初始值
    epochs = 100000# 对整个数据集的训练总次数

    for epoch in range(epochs):
     
      for x, y_true in zip(data, all_y_trues):
        # --- 进行前馈操作 (后面要用到这些变量，所以不直接调用feedforward函数)
        '''
        sum_h1 = self.w111 * x[0] + self.w112 * x[1] + self.w113 * x[2] +self.b11
        h1 = sigmoid(sum_h1)

        sum_h2 = self.w121 * x[0] + self.w122 * x[1] + self.w123 * x[2]+self.b12
        h2 = sigmoid(sum_h2)

        sum_h3 = self.w131 * x[0] + self.w132 * x[1] + self.w133 * x[2]+self.b13
        h3 = sigmoid(sum_h3)

        sum_o1 = self.w1 * h1 + self.w2 * h2 + + self.w3 * h3 + self.b1
        o1 = sigmoid(sum_o1)
        y_pred = o1
        '''
        sum_h11 = self.w111 * x[0] + self.w112 * x[1] + self.w113 * x[2] + self.b11
        h11 = sigmoid(sum_h11)

        sum_h12 = self.w121 * x[0] + self.w122 * x[1] + self.w123 * x[2] + self.b12
        h12 = sigmoid(sum_h12)

        sum_h13 = self.w131 * x[0] + self.w132 * x[1] + self.w133 * x[2] + self.b13
        h13 = sigmoid( sum_h13)

        sum_h21 = self.w211 * h11 + self.w212 * h12 + self.w213 * h13 + self.b21
        h21 = sigmoid(sum_h21)

        sum_h22 = self.w221 * h11 + self.w222 * h12 + self.w223 * h13 + self.b22
        h22 = sigmoid(sum_h22)

        sum_h23 = self.w231 * h11 + self.w232 * h12 + self.w233 * h13 + self.b23
        h23 = sigmoid(sum_h23)

        sum_o1 = self.w1 * h21 + self.w2 * h22 + + self.w3 * h23 + self.b1
        o1 = sigmoid(sum_o1)
        y_pred = o1

        

        # --- 计算偏导数.
        # --- 命名方式：d_L_d_w111 代表 "dL / dw111"，即 L对 w111求偏导
        d_L_d_ypred = -2 * (y_true - y_pred)

        # 神经元 o1
        d_ypred_d_w1 = h21 * deriv_sigmoid(sum_o1)
        d_ypred_d_w2 = h22 * deriv_sigmoid(sum_o1)
        d_ypred_d_w3 = h23 * deriv_sigmoid(sum_o1)
        d_ypred_d_b1 = deriv_sigmoid(sum_o1)

        d_ypred_d_h21 = self.w1 * deriv_sigmoid(sum_o1)
        d_ypred_d_h22 = self.w2 * deriv_sigmoid(sum_o1)
        d_ypred_d_h23 = self.w3 * deriv_sigmoid(sum_o1)

        # 神经元 h21
        d_h21_d_w211 = h11 * deriv_sigmoid(sum_h21)
        d_h21_d_w212 = h12 * deriv_sigmoid(sum_h21)
        d_h21_d_w213 = h13 * deriv_sigmoid(sum_h21)

        d_h21_d_h11 = self.w211 * deriv_sigmoid(sum_h21)
        d_h21_d_h12 = self.w212 * deriv_sigmoid(sum_h21)
        d_h21_d_h13 = self.w213 * deriv_sigmoid(sum_h21)
        
        d_h21_d_b21 = deriv_sigmoid(sum_h21)

        # 神经元 h22
        d_h22_d_w221 = h11 * deriv_sigmoid(sum_h22)
        d_h22_d_w222 = h12 * deriv_sigmoid(sum_h22)
        d_h22_d_w223 = h13 * deriv_sigmoid(sum_h22)
        
        d_h22_d_h11 = self.w221 * deriv_sigmoid(sum_h22)
        d_h22_d_h12 = self.w222 * deriv_sigmoid(sum_h22)
        d_h22_d_h13 = self.w223 * deriv_sigmoid(sum_h22)
        
        d_h22_d_b22 = deriv_sigmoid(sum_h22)

        # 神经元 h23
        d_h23_d_w231 = h11 * deriv_sigmoid(sum_h23)
        d_h23_d_w232 = h12 * deriv_sigmoid(sum_h23)
        d_h23_d_w233 = h13 * deriv_sigmoid(sum_h23)
        
        d_h23_d_h11 = self.w231 * deriv_sigmoid(sum_h23)
        d_h23_d_h12 = self.w232 * deriv_sigmoid(sum_h23)
        d_h23_d_h13 = self.w233 * deriv_sigmoid(sum_h23)
        
        d_h23_d_b23 = deriv_sigmoid(sum_h23)

        # 神经元 h11
        d_h11_d_w111 = x[0] * deriv_sigmoid(sum_h11)
        d_h11_d_w112 = x[1] * deriv_sigmoid(sum_h11)
        d_h11_d_w113 = x[2] * deriv_sigmoid(sum_h11)
        d_h11_d_b11 = deriv_sigmoid(sum_h11)

        # 神经元 h12
        d_h12_d_w121 = x[0] * deriv_sigmoid(sum_h12)
        d_h12_d_w122 = x[1] * deriv_sigmoid(sum_h12)
        d_h12_d_w123 = x[2] * deriv_sigmoid(sum_h12)
        d_h12_d_b12 = deriv_sigmoid(sum_h12)

        # 神经元 h13
        d_h13_d_w131 = x[0] * deriv_sigmoid(sum_h13)
        d_h13_d_w132 = x[1] * deriv_sigmoid(sum_h13)
        d_h13_d_w133 = x[2] * deriv_sigmoid(sum_h13)
        d_h13_d_b13 = deriv_sigmoid(sum_h13)


        

        # --- 更新权重（w）与偏移量（b）


        # 神经元 h11
        self.w111 -= learn_rate_1 * d_L_d_ypred * (d_ypred_d_h21 * d_h21_d_h11 + d_ypred_d_h22 * d_h22_d_h11 + d_ypred_d_h23 * d_h23_d_h11) * d_h11_d_w111
        self.w112 -= learn_rate_1 * d_L_d_ypred * (d_ypred_d_h21 * d_h21_d_h11 + d_ypred_d_h22 * d_h22_d_h11 + d_ypred_d_h23 * d_h23_d_h11) * d_h11_d_w112
        self.w113 -= learn_rate_1 * d_L_d_ypred * (d_ypred_d_h21 * d_h21_d_h11 + d_ypred_d_h22 * d_h22_d_h11 + d_ypred_d_h23 * d_h23_d_h11) * d_h11_d_w113
        self.b11 -= learn_rate_1 * d_L_d_ypred * (d_ypred_d_h21 * d_h21_d_h11 + d_ypred_d_h22 * d_h22_d_h11 + d_ypred_d_h23 * d_h23_d_h11) * d_h11_d_b11

        # 神经元 h12
        self.w121 -= learn_rate_1 * d_L_d_ypred * (d_ypred_d_h21 * d_h21_d_h12 + d_ypred_d_h22 * d_h22_d_h12 + d_ypred_d_h23 * d_h23_d_h12) * d_h12_d_w121
        self.w122 -= learn_rate_1 * d_L_d_ypred * (d_ypred_d_h21 * d_h21_d_h12 + d_ypred_d_h22 * d_h22_d_h12 + d_ypred_d_h23 * d_h23_d_h12) * d_h12_d_w122
        self.w123 -= learn_rate_1 * d_L_d_ypred * (d_ypred_d_h21 * d_h21_d_h12 + d_ypred_d_h22 * d_h22_d_h12 + d_ypred_d_h23 * d_h23_d_h12) * d_h12_d_w123
        self.b12 -= learn_rate_1 * d_L_d_ypred * (d_ypred_d_h21 * d_h21_d_h12 + d_ypred_d_h22 * d_h22_d_h12 + d_ypred_d_h23 * d_h23_d_h12) * d_h12_d_b12


         # 神经元 h13
        self.w131 -= learn_rate_1 * d_L_d_ypred * (d_ypred_d_h21 * d_h21_d_h13 + d_ypred_d_h22 * d_h22_d_h13 + d_ypred_d_h23 * d_h23_d_h13) * d_h13_d_w131
        self.w132 -= learn_rate_1 * d_L_d_ypred * (d_ypred_d_h21 * d_h21_d_h13 + d_ypred_d_h22 * d_h22_d_h13 + d_ypred_d_h23 * d_h23_d_h13) * d_h13_d_w132
        self.w133 -= learn_rate_1 * d_L_d_ypred * (d_ypred_d_h21 * d_h21_d_h13 + d_ypred_d_h22 * d_h22_d_h13 + d_ypred_d_h23 * d_h23_d_h13) * d_h13_d_w133
        self.b13 -= learn_rate_1 * d_L_d_ypred * (d_ypred_d_h21 * d_h21_d_h13 + d_ypred_d_h22 * d_h22_d_h13 + d_ypred_d_h23 * d_h23_d_h13) * d_h13_d_b13


        
        # 神经元 h21
        self.w211 -= learn_rate_2 * d_L_d_ypred * d_ypred_d_h21 * d_h21_d_w211
        self.w212 -= learn_rate_2 * d_L_d_ypred * d_ypred_d_h21 * d_h21_d_w212
        self.w213 -= learn_rate_2 * d_L_d_ypred * d_ypred_d_h21 * d_h21_d_w213
        self.b21 -= learn_rate_2 * d_L_d_ypred * d_ypred_d_h21 * d_h21_d_b21

        # 神经元 h22
        self.w221 -= learn_rate_2 * d_L_d_ypred * d_ypred_d_h22 * d_h22_d_w221
        self.w222 -= learn_rate_2 * d_L_d_ypred * d_ypred_d_h22 * d_h22_d_w222
        self.w223 -= learn_rate_2 * d_L_d_ypred * d_ypred_d_h22 * d_h22_d_w223
        self.b22 -= learn_rate_2 * d_L_d_ypred * d_ypred_d_h22 * d_h22_d_b22

         # 神经元 h23
        self.w231 -= learn_rate_2 * d_L_d_ypred * d_ypred_d_h23 * d_h23_d_w231
        self.w232 -= learn_rate_2 * d_L_d_ypred * d_ypred_d_h23 * d_h23_d_w232
        self.w233 -= learn_rate_2 * d_L_d_ypred * d_ypred_d_h23 * d_h23_d_w233
        self.b23 -= learn_rate_2 * d_L_d_ypred * d_ypred_d_h23 * d_h23_d_b23



        # 神经元 o1
        self.w1 -= learn_rate_o * d_L_d_ypred * d_ypred_d_w1
        self.w2 -= learn_rate_o * d_L_d_ypred * d_ypred_d_w2
        self.w3 -= learn_rate_o * d_L_d_ypred * d_ypred_d_w3
        self.b1 -= learn_rate_o * d_L_d_ypred * d_ypred_d_b1



      y_preds = np.apply_along_axis(self.feedforward, 1, data)

      '''
      accuacy = mse_accuacy(all_y_trues, y_preds)
      if accuacy == 1:
        if learn_rate > 0.01:
          learn_rate = learn_rate - 0.00098
      '''

        
      # --- 在每100次迭代结束后计算总 loss并打印出来
      if epoch % 1000 == 0:
        y_preds = np.apply_along_axis(self.feedforward, 1, data)
        loss = mse_loss(all_y_trues, y_preds)
        accuacy = mse_accuacy(all_y_trues, y_preds)
        #print("Epoch: %d loss: %.8f accuacy: %.4f learn_rate: %4f" % (epoch, loss, accuacy,learn_rate))
        print("Epoch: %d loss: %.8f accuacy: %.4f" % (epoch, loss, accuacy))


##输出参数
    print (self.w111)
    print (self.w112)
    print (self.w113)
    print (self.w121)
    print (self.w122)
    print (self.w123)
    print (self.b11)
    print (self.b12)
    print (self.b13)



data = np.array([
  [1.366676313,-1.279359023,1.293780024],
  [1.378805762,-1.198331446,1.236329352],
  [1.247836588,-1.179425011,1.199396777],
  [1.187478137,-1.174023172,1.154256963],
  [1.090442541,-0.987659744,0.973697706],
  [0.822006272,-0.809399073,0.821863786],
  [0.580861265,-0.555512662,0.628993672],
  [0.241525476,-0.38265383,0.407398221],
  [-0.046404551,-0.250308786,0.169388292],
  [-0.159757145,0.125118991,-0.048103539],
  [-0.486241493,0.265566792,-0.306631565],
  [-0.678435508,0.433023786,-0.57747045],
  [-0.804350745,0.70851755,-0.762133325],
  [-1.01185097	,0.902983737,-0.95500344],
  [-1.083031413,1.059659673,-1.176598891],
  [-1.161509649,1.229064178,-1.266878519],
  [-1.221089926,1.51074188,-1.361261767],
  [-1.262960952,1.581996158,-1.431023297],  
  ])

all_y_trues = np.array([
  0.013888889,
  0.027777778,
  0.041666667,
  0.055555556,
  0.111111111,
  0.166666667,
  0.222222222,
  0.277777778,
  0.333333333,
  0.388888889,
  0.444444444,
  0.5,
  0.555555556,
  0.611111111,
  0.666666667,
  0.722222222,
  0.777777778,
  0.833333333,
  ])


with open('data.txt','a') as f:
  f.truncate(0)

# 训练我们的神经网络!
for i in range(1,51):
  print(i)
  network = OurNeuralNetwork()
  network.train(data, all_y_trues)


  Tr0 = np.array([1.366676313,-1.279359023,1.293780024])
  Tr1 = np.array([1.378805762,-1.198331446,1.236329352])
  Tr2 = np.array([1.247836588	,-1.179425011,1.199396777])
  Tr3 = np.array([1.187478137	,-1.174023172,1.154256963])
  Tr4 = np.array([1.090442541,-0.987659744,0.973697706])
  Tr5 = np.array([0.822006272,-0.809399073,0.821863786])
  Tr6 = np.array([0.580861265,-0.555512662,0.628993672])
  Tr7 = np.array([0.241525476,-0.38265383,0.407398221])
  Tr8 = np.array([-0.046404551,-0.250308786,0.169388292])
  Tr9 = np.array([-0.159757145,0.125118991,-0.048103539])
  Tr10= np.array([-0.486241493,0.265566792,-0.306631565])
  Tr11= np.array([-0.678435508,0.433023786	,-0.57747045])
  Tr12= np.array([-0.804350745,0.70851755,-0.762133325])
  Tr13= np.array([-1.01185097,0.902983737,-0.95500344])
  Tr14= np.array([-1.083031413,1.059659673,-1.176598891])
  Tr15= np.array([-1.161509649,1.229064178	,-1.266878519])
  Tr16= np.array([-1.221089926,1.51074188,-1.361261767])
  Tr17= np.array([-1.262960952,1.581996158,-1.431023297])
  Tr18= np.array([0.223331301,-0.34484096,0.284289637])
  Tr19= np.array([0.163694841,-0.307028091,0.271978779])
  Tr20= np.array([0.167737991,-0.339439122	,0.271978779])



  CTr0 = network.feedforward(Tr0)*0.18
  CTr1 = network.feedforward(Tr1)*0.18
  CTr2 = network.feedforward(Tr2)*0.18
  CTr3 = network.feedforward(Tr3)*0.18
  CTr4 = network.feedforward(Tr4)*0.18
  CTr5 = network.feedforward(Tr5)*0.18
  CTr6 = network.feedforward(Tr6)*0.18
  CTr7 = network.feedforward(Tr7)*0.18
  CTr8 = network.feedforward(Tr8)*0.18
  CTr9 = network.feedforward(Tr9)*0.18
  CTr10 = network.feedforward(Tr10)*0.18
  CTr11 = network.feedforward(Tr11)*0.18
  CTr12 = network.feedforward(Tr12)*0.18
  CTr13 = network.feedforward(Tr13)*0.18
  CTr14 = network.feedforward(Tr14)*0.18
  CTr15 = network.feedforward(Tr15)*0.18
  CTr16 = network.feedforward(Tr16)*0.18
  CTr17 = network.feedforward(Tr17)*0.18
  CTr18 = network.feedforward(Tr18)*0.18
  CTr19 = network.feedforward(Tr19)*0.18
  CTr20 = network.feedforward(Tr20)*0.18
                 
  print (CTr0 )
  print (CTr1 )
  print (CTr2 )
  print (CTr3 )
  print (CTr4 )
  print (CTr5 )
  print (CTr6 )
  print (CTr7 )
  print (CTr8 )
  print (CTr9 )
  print (CTr10 )
  print (CTr11 )
  print (CTr12 )
  print (CTr13 )
  print (CTr14 )
  print (CTr15 )
  print (CTr16 )
  print (CTr17 )
  print (CTr18 )
  print (CTr19 )
  print (CTr20 )


  C=[CTr0,CTr1,CTr2,CTr3,CTr4,CTr5,CTr6,CTr7,CTr8,CTr9,CTr10,CTr11,CTr12,CTr13,CTr14,CTr15,CTr16,CTr17,CTr18,CTr19,CTr20]
 ## 修改前面对应文件名
  with open('data.txt','a') as f:
    f.write(str(C)+ '\n')


