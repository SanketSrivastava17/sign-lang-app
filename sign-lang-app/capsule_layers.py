"""
Capsule Network Layers for TensorFlow/Keras
Implements custom layers required for Capsule Networks
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np


def squash(vectors, axis=-1):
    """
    Squashing function to ensure capsule output vectors have unit length
    
    Args:
        vectors: Input vectors to be squashed
        axis: Axis along which to apply squashing
        
    Returns:
        Squashed vectors with magnitudes between 0 and 1
    """
    s_squared_norm = tf.reduce_sum(tf.square(vectors), axis, keepdims=True)
    scale = s_squared_norm / (1 + s_squared_norm) / tf.sqrt(s_squared_norm + keras.backend.epsilon())
    return scale * vectors


class CapsuleLayer(layers.Layer):
    """
    Capsule Layer for routing-by-agreement (matches training script)
    """
    def __init__(self, num_capsule, dim_capsule, routings=3, **kwargs):
        super(CapsuleLayer, self).__init__(**kwargs)
        self.num_capsule = num_capsule
        self.dim_capsule = dim_capsule
        self.routings = routings
        self.kernel_initializer = tf.keras.initializers.get('glorot_uniform')

    def build(self, input_shape):
        # input_shape: (batch, input_num_capsule, input_dim_capsule)
        self.input_num_capsule = input_shape[1]
        self.input_dim_capsule = input_shape[2]

        # Weight Matrix W: (1, input_caps, output_caps, output_dim, input_dim)
        self.W = self.add_weight(shape=[1, self.input_num_capsule, self.num_capsule,
                                        self.dim_capsule, self.input_dim_capsule],
                                 initializer=self.kernel_initializer,
                                 name='W')
        self.built = True

    def call(self, inputs):
        # Expand inputs: (batch, input_num, 1, input_dim, 1)
        inputs_expand = tf.expand_dims(tf.expand_dims(inputs, 2), -1)

        # Tile inputs: (batch, input_num, num_caps, input_dim, 1)
        inputs_tiled = tf.tile(inputs_expand, [1, 1, self.num_capsule, 1, 1])

        # Matrix Mul: (..., 16, 8) * (..., 8, 1) -> (..., 16, 1)
        u_hat = tf.matmul(self.W, inputs_tiled)

        # Remove last dim: (batch, input_num, num_caps, 16)
        u_hat = tf.squeeze(u_hat, axis=-1)

        # Stop gradients for the routing loop
        u_hat_stopped = tf.stop_gradient(u_hat)

        # Initialize routing logits b
        b = tf.zeros(shape=[tf.shape(inputs)[0], self.input_num_capsule, self.num_capsule, 1])

        # Dynamic Routing
        for i in range(self.routings):
            c = tf.nn.softmax(b, axis=2)

            # Last iteration: use original u_hat for gradient flow
            if i == self.routings - 1:
                s = tf.reduce_sum(c * u_hat, axis=1, keepdims=True)
                v = self.squash(s)
            else:
                s = tf.reduce_sum(c * u_hat_stopped, axis=1, keepdims=True)
                v = self.squash(s)

                # Update b
                v_tiled = tf.tile(v, [1, self.input_num_capsule, 1, 1])
                agreement = tf.reduce_sum(u_hat_stopped * v_tiled, axis=-1, keepdims=True)
                b += agreement

        return tf.squeeze(v, axis=1)

    def squash(self, vectors):
        s_squared_norm = tf.reduce_sum(tf.square(vectors), axis=-1, keepdims=True)
        scale = s_squared_norm / (1 + s_squared_norm) / tf.sqrt(s_squared_norm + keras.backend.epsilon())
        return scale * vectors

    def compute_output_shape(self, input_shape):
        return tuple([None, self.num_capsule, self.dim_capsule])

    def get_config(self):
        config = {
            'num_capsule': self.num_capsule,
            'dim_capsule': self.dim_capsule,
            'routings': self.routings
        }
        base_config = super(CapsuleLayer, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))


class PrimaryCap(layers.Layer):
    """
    Primary Capsule Layer
    
    Args:
        dim_capsule: Dimension of each capsule
        n_channels: Number of capsule channels
        kernel_size: Convolution kernel size
        strides: Convolution strides
        padding: Convolution padding
    """
    
    def __init__(self, dim_capsule, n_channels, kernel_size, strides=1, padding='valid', **kwargs):
        super(PrimaryCap, self).__init__(**kwargs)
        self.dim_capsule = dim_capsule
        self.n_channels = n_channels
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding

    def build(self, input_shape):
        self.conv = layers.Conv2D(
            filters=self.dim_capsule * self.n_channels,
            kernel_size=self.kernel_size,
            strides=self.strides,
            padding=self.padding,
            name='primarycap_conv')
        self.built = True

    def call(self, inputs):
        outputs = self.conv(inputs)
        # Reshape to capsules
        outputs = layers.Reshape(target_shape=[-1, self.dim_capsule])(outputs)
        return squash(outputs)

    def get_config(self):
        config = {
            'dim_capsule': self.dim_capsule,
            'n_channels': self.n_channels,
            'kernel_size': self.kernel_size,
            'strides': self.strides,
            'padding': self.padding
        }
        base_config = super(PrimaryCap, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))


def length(vectors):
    """
    Compute length of vectors (capsule output magnitude)
    """
    return tf.sqrt(tf.reduce_sum(tf.square(vectors), axis=-1, keepdims=False) + keras.backend.epsilon())


class Length(layers.Layer):
    """
    Compute the length of vectors. This is used to compute a capsule's output vector magnitude.
    """
    def call(self, inputs, **kwargs):
        return length(inputs)

    def compute_output_shape(self, input_shape):
        return input_shape[:-1]

    def get_config(self):
        config = super(Length, self).get_config()
        return config


def custom_capsnet_output(x):
    """
    CapsNet output layer - computes the length of each capsule vector
    This function is used in the Lambda layer
    """
    return tf.sqrt(tf.reduce_sum(tf.square(x), axis=-1, keepdims=False) + keras.backend.epsilon())
