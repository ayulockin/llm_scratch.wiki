Implementing attention is all you need seems to be an easy task, but there are a lot of implementation details that we often overlook. This wiki will be a log for all the "gotchas" we find while we implement Transformers.

1. The authors scale the embeddings while training. I could not find a justification to this.
2. The sine cosine positional encoding is set to 512 -- this is an absolute encoding. Later we might want to have something trainable or implement RoPE from scratch.
3. The encoder and the decoder has two different embedding layers. I was under the influence that they use the same embedding layer, which would make sense as the tokenizer (which has the vocab size) is the same for encoder and decoder. (Maybe I am misreading this?)
4. Dropout of embedding is a first for me.
5. The decoder embedding weights (vocab x model_dim) is shared with the lm_head linear layer (model_dim x vocab). This is an eye opener, as this is a large matrix, and has the same shape both places. It only makes sense to share them.
6. The padding mask and the causal mask is going to bite you here and there if not implemented correctly. The causal mask is used in the decoder, while the padding mask is used both in the encoder and the decoder.
7. We have to remember that masks are useful for two things:
  a. When calculating loss. We would not like to compute loss for the padded tokens. Using the padding mask we can fill the pad tokens with -100 and then ask our criterion to ignore that index. (Also note implementation differences, torch criterion ignores -100).
  b. When attending to tokens inside attention. We use the mask to apply `-inf` to places where we do not want to attend. (Just before softmax).