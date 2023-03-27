# Scale Factor
lptorch supports only $2^n$ scale factor, which can be implemented with bit shift operation.  
lptorch provides a scale tracking method to adjust $n$ of scale factor on the fly during the training phase.  
`Reference:` https://ieeexplore.ieee.org/abstract/document/9515082


# Quant Class
>`CLASS` **lptorch.quant.quant(_qformat_, _room=0_, _tracking=True_, _stochastic=False_, _ch_wise=False_, _ch_dim=0_)**
<br/><br/>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`qformat` is class object of **Qauntization Format**.  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`room` is headroom for tracking $n$. If maximum absolute value of input is bigger than $2^{n+1-room}$, increase $n$ by 1 for next iteration. If maximum absolute value of input is smaller than $2^{n-room}$, decrease $n$ by 1 for next iteration. If your data fluctuates a lot and exact representation is important, set `room` to a positive value. Set `room` to a negative value to clamp large number which are outliers.  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`tracking` means whether to adjust the scale value or not.  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`stochastic` means whether to perform the round deterministically or stochastically in quantization.  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`ch_wise` indicates whether to use one scale factor for all data or a separate scale factor for each channel.    
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`ch_dim` indicates which dimension in the input tensor is channel. Used only when `ch_wise` is **True**.  
<br/>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`FUNCTION` **quantize(_input_, _scale=None_, _room=None_)**  
<br/>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
`input` is input tensor that will be quantized. (device must be cuda)
<br/>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
`scale` is pytorch tensor which represents $n$ of scale factor. (dtype=torch.int) If `scale` is None, lptorch find $n$ with `input` tensor.
<br/>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
`room` is headroom for tracking $n$. If `room` is None, above `room` of class quant is used.  
<br/>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`FUNCTION` **hysteresis(_pre_input_, _input_, _scale=None_, _room=None_)**  
<br/>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
`pre_input` is previous quantized data. (device must be cuda)
<br/>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
`input` is input tensor that will be quantized. (device must be cuda)
<br/>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
`scale` is pytorch tensor which represents $n$ of scale factor. (dtype=torch.int) If `scale` is None, lptorch find $n$ with `input` tensor.
<br/>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
`room` is headroom for tracking $n$. If `room` is None, above `room` of class quant is used.
<br/><br/>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
hysteresis quantization (https://openreview.net/forum?id=3HJOA-1hb0e)
```
int4_format = lptorch.quant.linear_format(4)
int4_quant = lptorch.quant.quant(int4_format)
data = torch.rand(10).cuda() # tensor([0.4963, 0.7682, 0.0885, 0.1320, 0.3074, 0.6341, 0.4901, 0.8964, 0.4556, 0.6323], device='cuda:0')
qdata = int4_quant.quantize(data) # tensor([0.5000, 0.7500, 0.1250, 0.1250, 0.2500, 0.6250, 0.5000, 0.8750, 0.5000, 0.6250], device='cuda:0')
```