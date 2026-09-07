import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from base_bert import BertPreTrainedModel
from utils import get_extended_attention_mask


class BertSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        # initialize the linear transformation layers for key, value, query
        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)
        # this dropout is applied to normalized attention scores following the original implementation of transformer
        # although it is a bit unusual, we empirically observe that it yields better performance
        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)

    def transform(self, x, linear_layer):
        # the corresponding linear_layer of k, v, q are used to project the hidden_state (x)
        bs, seq_len = x.shape[:2]
        proj = linear_layer(x)
        # next, we need to produce multiple heads for the proj
        # this is done by spliting the hidden state to self.num_attention_heads, each of size self.attention_head_size
        proj = proj.view(bs, seq_len, self.num_attention_heads, self.attention_head_size)
        # by proper transpose, we have proj of [bs, num_attention_heads, seq_len, attention_head_size]
        proj = proj.transpose(1, 2)
        return proj

    def attention(self, key, query, value, attention_mask):
        # each attention is calculated following eq (1) of https://arxiv.org/pdf/1706.03762.pdf.
        # attention scores are calculated by multiplying queries and keys
        # and get back a score matrix S of [bs, num_attention_heads, seq_len, seq_len]
        # S[*, i, j, k] represents the (unnormalized) attention score between the j-th
        # and k-th token, given by i-th attention head before normalizing the scores,
        # use the attention mask to mask out the padding token scores.

        # Note again: in the attention_mask non-padding tokens are marked with 0 and
        # adding tokens with a large negative number.

        ### TODO
        # Normalize the scores.
        # Multiply the attention scores to the value and get back V'.
        # Next, we need to concat multi-heads and recover the original shape
        # [bs, seq_len, num_attention_heads * attention_head_size = hidden_size].

        # Compute raw attention scores: [bs, heads, seq_len, seq_len]
        scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(self.attention_head_size)
        # Apply attention mask (large negative on padding positions)
        scores = scores + attention_mask
        # Normalize scores with softmax and apply dropout
        attn_weights = self.dropout(F.softmax(scores, dim=-1))
        # Multiply attention weights by values: [bs, heads, seq_len, head_size]
        context = torch.matmul(attn_weights, value)
        # Concat heads and recover original shape: [bs, seq_len, hidden_size]
        bs, _, seq_len, _ = context.shape
        context = context.transpose(1, 2).contiguous().view(bs, seq_len, self.all_head_size)
        return context

    def forward(self, hidden_states, attention_mask):
        """
        hidden_states: [bs, seq_len, hidden_state]
        attention_mask: [bs, 1, 1, seq_len]
        output: [bs, seq_len, hidden_state]
        """
        # first, we have to generate the key, value, query for each token for multi-head attention w/ transform (more details inside the function)
        # of *_layers are of [bs, num_attention_heads, seq_len, attention_head_size]
        key_layer = self.transform(hidden_states, self.key)
        value_layer = self.transform(hidden_states, self.value)
        query_layer = self.transform(hidden_states, self.query)
        # calculate the multi-head attention
        attn_value = self.attention(key_layer, query_layer, value_layer, attention_mask)
        return attn_value


class BertLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        # multi-head attention
        self.self_attention = BertSelfAttention(config)
        # add-norm
        self.attention_dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.attention_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attention_dropout = nn.Dropout(config.hidden_dropout_prob)
        # feed forward
        self.interm_dense = nn.Linear(config.hidden_size, config.intermediate_size)
        self.interm_af = F.gelu
        # another add-norm
        self.out_dense = nn.Linear(config.intermediate_size, config.hidden_size)
        self.out_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.out_dropout = nn.Dropout(config.hidden_dropout_prob)
        # Optional sparse Mixture-of-Experts feed-forward (Bonus Task D.2). It
        # stays None for every ordinary minBERT run; moe.convert_bert_to_moe
        # installs a block here and removes the dense projections above.
        self.moe = None

    def add_norm(self, input, output, dense_layer, dropout, ln_layer):
        """
        Apply residual connection to any layer and normalize the output.
        This function is applied after the multi-head attention layer or the feed forward layer.

        input: the input of the previous layer
        output: the output of the previous layer
        dense_layer: used to transform the output
        dropout: the dropout to be applied
        ln_layer: the layer norm to be applied
        """
        ### TODO
        # Hint: Remember that BERT applies dropout to the output of each sub-layer,
        # before it is added to the sub-layer input and normalized.

        return ln_layer(input + dropout(dense_layer(output)))

    def forward(self, hidden_states, attention_mask, token_mask=None):
        """
        A single pass of the bert layer.

        hidden_states: either from the embedding layer (first bert layer) or from the previous bert layer
        as shown in the left of Figure 1 of https://arxiv.org/pdf/1706.03762.pdf.
        attention_mask: the mask for the attention layer
        token_mask: the unexpanded 0/1 padding mask, used only by a sparse MoE
            feed-forward so that padded positions are never routed.

        each block consists of
        1. a multi-head attention layer (BertSelfAttention)
        2. a add-norm that takes the input and output of the multi-head attention layer
        3. a feed forward layer
        4. a add-norm that takes the input and output of the feed forward layer
        """
        ### TODO

        # 1. Multi-head self-attention
        attn_output = self.self_attention(hidden_states, attention_mask)
        # 2. Add & Norm after attention
        hidden_states = self.add_norm(hidden_states, attn_output,
                                      self.attention_dense, self.attention_dropout,
                                      self.attention_layer_norm)
        if self.moe is None:
            # 3. Feed-forward
            ff_output = self.interm_af(self.interm_dense(hidden_states))
            # 4. Add & Norm after feed-forward
            hidden_states = self.add_norm(hidden_states, ff_output,
                                          self.out_dense, self.out_dropout,
                                          self.out_layer_norm)
        else:
            # 3./4. The sparse mixture already returns hidden-size vectors, so the
            # add-norm uses the identity instead of a further dense projection.
            moe_output = self.moe(hidden_states, token_mask)
            hidden_states = self.out_layer_norm(
                hidden_states + self.out_dropout(moe_output)
            )
        return hidden_states


class BertModel(BertPreTrainedModel):
    """
    the bert model returns the final embeddings for each token in a sentence
    it consists
    1. embedding (used in self.embed)
    2. a stack of n bert layers (used in self.encode)
    3. a linear transformation layer for [CLS] token (used in self.forward, as given)
    """

    def __init__(self, config):
        super().__init__(config)
        self.config = config

        # embedding
        self.word_embedding = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.pos_embedding = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.tk_type_embedding = nn.Embedding(config.type_vocab_size, config.hidden_size)
        self.embed_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.embed_dropout = nn.Dropout(config.hidden_dropout_prob)
        # position_ids (1, len position emb) is a constant, register to buffer
        position_ids = torch.arange(config.max_position_embeddings).unsqueeze(0)
        self.register_buffer("position_ids", position_ids)

        # bert encoder
        self.bert_layers = nn.ModuleList(
            [BertLayer(config) for _ in range(config.num_hidden_layers)]
        )

        # for [CLS] token
        self.pooler_dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.pooler_af = nn.Tanh()

        self.init_weights()

    def embed(self, input_ids, token_type_ids=None):
        input_shape = input_ids.size()
        seq_length = input_shape[1]

        # Get word embedding from self.word_embedding into input_embeds.
        inputs_embeds = self.word_embedding(input_ids)
        ### TODO


        # Get position index and position embedding from self.pos_embedding into pos_embeds.
        pos_ids = self.position_ids[:, :seq_length]

        pos_embeds = self.pos_embedding(pos_ids)
        ### TODO


        # Token type (segment) ids. For a single sentence these are all 0; for a
        # sentence pair encoded as [CLS] a [SEP] b [SEP] the second segment is 1,
        # which activates BERT's pretrained segment-B embedding.
        if token_type_ids is None:
            tk_type_ids = torch.zeros(input_shape, dtype=torch.long, device=input_ids.device)
        else:
            tk_type_ids = token_type_ids
        tk_type_embeds = self.tk_type_embedding(tk_type_ids)

        ### TODO
        # Add three embeddings together; then apply embed_layer_norm and dropout and
        # return the hidden states.

        hidden_states = inputs_embeds + pos_embeds + tk_type_embeds
        hidden_states = self.embed_layer_norm(hidden_states)
        hidden_states = self.embed_dropout(hidden_states)
        return hidden_states

    def encode(self, hidden_states, attention_mask, output_hidden_states=False):
        """
        hidden_states: the output from the embedding layer [batch_size, seq_len, hidden_size]
        attention_mask: [batch_size, seq_len]
        output_hidden_states: if True, also return the output of every bert_layer
            (not just the last one) as a list of [batch_size, seq_len, hidden_size] tensors
        """
        # get the extended attention mask for self attention
        # returns extended_attention_mask of [batch_size, 1, 1, seq_len]
        # non-padding tokens with 0 and padding tokens with a large negative number
        extended_attention_mask: torch.Tensor = get_extended_attention_mask(
            attention_mask, self.dtype
        )

        # collect the output of every layer when requested, leaving the
        # default path (used by predict_sentiment/predict_paraphrase/predict_paraphrase_types) untouched
        all_hidden_states = [] if output_hidden_states else None

        # pass the hidden states through the encoder layers
        for i, layer_module in enumerate(self.bert_layers):
            # feed the encoding from the last bert_layer to the next
            hidden_states = layer_module(
                hidden_states, extended_attention_mask, token_mask=attention_mask
            )
            if output_hidden_states:
                all_hidden_states.append(hidden_states)

        if output_hidden_states:
            return hidden_states, all_hidden_states
        return hidden_states

    def forward(self, input_ids, attention_mask, token_type_ids=None, output_hidden_states=False):
        """
        input_ids: [batch_size, seq_len], seq_len is the max length of the batch
        attention_mask: same size as input_ids, 1 represents non-padding tokens, 0 represents padding tokens
        token_type_ids: same size as input_ids; 0 for segment A, 1 for segment B.
            Defaults to all-zeros, which reproduces the single-sentence behaviour.
        output_hidden_states: if True, the returned dict also contains a "hidden_states" key
            with the output of all 12 bert layers, for layer-wise analysis
        """
        # get the embedding for each input token
        embedding_output = self.embed(input_ids=input_ids, token_type_ids=token_type_ids)

        # feed to a transformer (a stack of BertLayers)
        if output_hidden_states:
            sequence_output, all_hidden_states = self.encode(
                embedding_output, attention_mask=attention_mask, output_hidden_states=True
            )
        else:
            sequence_output = self.encode(embedding_output, attention_mask=attention_mask)

        # get cls token hidden state
        first_tk = sequence_output[:, 0]
        first_tk = self.pooler_dense(first_tk)
        first_tk = self.pooler_af(first_tk)

        outputs = {"last_hidden_state": sequence_output, "pooler_output": first_tk}
        if output_hidden_states:
            outputs["hidden_states"] = all_hidden_states
        return outputs
