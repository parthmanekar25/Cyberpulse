"""
CyberPulseAI — Attention Layer Module
Maps to: "Bi-LSTM/Attention" in the architecture diagram
"""
import tensorflow as tf
from tensorflow.keras import layers


class SelfAttention(layers.Layer):
    """
    Self-attention layer for Bi-LSTM output.
    Learns which timesteps are most important for classification.
    
    Attention(H) = softmax(tanh(H · W_a + b_a) · v_a)
    context = sum(alpha_t * h_t)
    """
    def __init__(self, units=64, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        self.W = self.add_weight(
            name="attention_W", shape=(input_shape[-1], self.units),
            initializer="glorot_uniform", trainable=True
        )
        self.b = self.add_weight(
            name="attention_b", shape=(self.units,),
            initializer="zeros", trainable=True
        )
        self.v = self.add_weight(
            name="attention_v", shape=(self.units, 1),
            initializer="glorot_uniform", trainable=True
        )

    def call(self, inputs):
        # inputs shape: (batch, timesteps, features)
        score = tf.nn.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)
        attention_weights = tf.nn.softmax(
            tf.tensordot(score, self.v, axes=1), axis=1
        )
        # attention_weights shape: (batch, timesteps, 1)
        context = tf.reduce_sum(inputs * attention_weights, axis=1)
        return context

    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units})
        return config
