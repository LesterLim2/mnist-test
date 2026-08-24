import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt

class Mnist():
    def __init__(self):
        #x = 28x28 numbers
        #y the intended number of the numbers displayed in x
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

        self.model = Sequential()
        self.x_train = x_train
        self.x_test = x_test
        self.y_train = y_train
        self.y_test = y_test

        self.optimise()
        self.encode()
        self.initialise_model()
        self.train()

    def optimise(self):
        #flattening data
        self.x_train = self.x_train.reshape(60000, 784)
        self.x_test = self.x_test.reshape(10000,784)
        #normalising data to floating point between 0 and 1
        self.x_train = self.x_train/255
        self.x_test = self.x_test/255

    def encode(self):
        #converts each entry in y to an array of 10 elements (0-9) with the correct answer (1 output) being 1 and the rest 0
        self.y_train = tf.keras.utils.to_categorical(self.y_train, 10)
        self.y_test = tf.keras.utils.to_categorical(self.y_test, 10)

    def initialise_model(self):
        #Dense = how many neurons per layer relu = the function to minimise the weights from 0 -1 and input shape is number of input parameters
        #in this case it is 784, due to the input being a 1d 784 shape, each being 1 parameter
        self.model.add(Dense(units = 512,activation = "relu",input_shape = (784,)))
        #hidden layers, each layer adds creates further optimisations for greater optimisations.
        self.model.add(Dense(units = 512, activation='relu'))
        #output, units = 10 as we are guessing numbers from 0-10 activation is softmax, as output of previous hidden layers may be greter than 1. 
        #softmax just normalises it for the probabilities to add up to 1/100%
        self.model.add(Dense(units = 10, activation='softmax'))
        #its just a summary lil bro.. idk what to explain
        print(self.model.summary())
        self.model.compile(loss='categorical_crossentropy', metrics=['accuracy'])

    def train(self):
        output = self.model.fit(
            self.x_train,self.y_train,epochs = 5,verbose = 1, validation_data = (self.x_test,self.y_test)
        )
                
    def plot(self):
        image = self.x_train[0]
        plt.imshow(image,cmap="gray")
        plt.show()

def main():
    mnist_test = Mnist()


if __name__== '__main__':
    main()