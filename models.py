import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class CustomCNN(nn.Module):
    def __init__(self, model_cfg):
        super().__init__()
        in_ch = 3
        # feature extractor
        features = []
        for block in model_cfg.get('feature_extractor_blocks', []):
            out_ch = block['channels']
            num_convs = block.get('num_convs', 2)
            
            # each block has several Conv+BN+ReLU layers
            for _ in range(num_convs):
                features.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1))
                features.append(nn.BatchNorm2d(out_ch))
                features.append(nn.ReLU(inplace=True))
                in_ch = out_ch
            
            # each block ends with pooling and Dropout
            features.append(nn.MaxPool2d(2))
            if block.get('dropout', 0) > 0:
                features.append(nn.Dropout2d(block['dropout']))

        self.features = nn.Sequential(*features)
        
        # Adaptive pooling to a fixed size (e.g., 4x4) before the classifier
        avgpool_size = model_cfg.get('avgpool_size', (4, 4))
        avgpool_size = tuple(avgpool_size) if isinstance(avgpool_size, list) else avgpool_size
        self.avgpool = nn.AdaptiveAvgPool2d(avgpool_size)

        # 3. fully connected layers as classifier
        fc_layers = []
        fc_in = in_ch * avgpool_size[0] * avgpool_size[1]
        for fc_cfg in model_cfg.get('fc_layers', []):
            fc_layers.append(nn.Linear(fc_in, fc_cfg['out_features']))
            fc_layers.append(nn.ReLU(inplace=True))
            if fc_cfg.get('dropout', 0) > 0:
                fc_layers.append(nn.Dropout(fc_cfg['dropout']))
            fc_in = fc_cfg['out_features']
            
        fc_layers.append(nn.Linear(fc_in, model_cfg.get('num_classes', 37)))
        self.classifier = nn.Sequential(*fc_layers)

        self._init_weights()

    def _init_weights(self):
        # He initialization for Conv layers, and standard initialization for BatchNorm and Linear layers
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
#==============PyramidNet ==============
class ShakeDrop(nn.Module):
    def __init__(self, p_drop=0.5, alpha_range=(-1, 1)):
        super().__init__()
        self.p_drop = p_drop
        self.alpha_range = alpha_range

    def forward(self, x):
        if not self.training:
            return x * (1 - self.p_drop)

        batch_size = x.size(0)
        gate = torch.bernoulli(
            torch.ones(batch_size, device=x.device) * (1 - self.p_drop))
        alpha = torch.rand(batch_size, device=x.device)
        alpha = alpha * (self.alpha_range[1] - self.alpha_range[0])
        alpha = alpha + self.alpha_range[0]

        mask = (gate + (1 - gate) * alpha).view(-1, 1, 1, 1)
        output = x * mask

        beta = torch.rand(batch_size, device=x.device).view(-1, 1, 1, 1)
        return BackwardShake.apply(output, beta, mask)


class BackwardShake(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output, beta, mask):
        ctx.save_for_backward(beta, mask)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        beta, mask = ctx.saved_tensors
        grad_input = grad_output * (mask + (1 - mask) * beta)
        return grad_input, None, None


class PyramidNet(nn.Module):
    class BottleneckBlock(nn.Module):
        def __init__(self, in_channel, out_channel, stride,
                     p_shakedrop=1.0, downsample=None):
            super(PyramidNet.BottleneckBlock, self).__init__()

            self.shake_drop = ShakeDrop(p_shakedrop)
            self.layers = nn.Sequential(
                nn.BatchNorm2d(in_channel),
                nn.Conv2d(in_channel, out_channel, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channel),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channel, out_channel, kernel_size=3,
                          stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(out_channel),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channel, out_channel * 4,
                          kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channel * 4),
            )
            self.downsample = downsample

        def forward(self, x):
            out = self.layers(x)
            out = self.shake_drop(out)

            if self.downsample is None:
                shortcut = x
                shortcut_size = out.size()[2:4]
            else:
                shortcut = self.downsample(x)
                shortcut_size = shortcut.size()[2:4]

            assert shortcut_size == out.size()[2:4]

            batch_size = out.size()[0]
            padding_channels = out.size()[1] - shortcut.size()[1]
            assert padding_channels >= 0

            if padding_channels > 0:
                padding = torch.zeros(
                    batch_size,
                    padding_channels,
                    shortcut_size[0],
                    shortcut_size[1],
                    device=shortcut.device,
                    dtype=shortcut.dtype,
                    requires_grad=False,
                )
                shortcut = torch.cat([shortcut, padding], dim=1)

            out = out + shortcut
            return out

    def __init__(self, depth, alpha, num_classes=10, stem='cifar'):
        super(PyramidNet, self).__init__()

        assert ((depth - 2) % 9) == 0
        if stem not in {'cifar', 'imagenet'}:
            raise ValueError(f"Unknown PyramidNet stem: {stem}")

        self.n = int((depth - 2) / 9)
        self.additive_rate = alpha / (3.0 * self.n)
        self.ps_shakedrop = [
            1 - (1.0 - (0.5 / (3 * self.n)) * (i + 1))
            for i in range(3 * self.n)
        ]

        if stem == 'imagenet':
            self.conv_group_1 = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=7, stride=2, padding=3,
                          bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            )
        else:
            self.conv_group_1 = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1,
                          bias=False),
                nn.BatchNorm2d(16),
            )

        self.in_channels = 16
        self.featuremap_dim = 16

        self.conv_group_2 = self.conv_group_maker(2)
        self.conv_group_3 = self.conv_group_maker(3)
        self.conv_group_4 = self.conv_group_maker(4)

        self.final_group = nn.Sequential(
            nn.BatchNorm2d(self.in_channels),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(self.in_channels, num_classes),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n_para = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2 / n_para))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def conv_group_maker(self, group_id):
        if group_id == 2:
            stride = 1
            downsample = None
        else:
            stride = 2
            downsample = nn.AvgPool2d((2, 2), stride=(2, 2), ceil_mode=True)

        layers = []

        temp = self.featuremap_dim + self.additive_rate
        layers.append(self.BottleneckBlock(
            self.in_channels, int(round(temp)), stride,
            self.ps_shakedrop[0], downsample))
        self.featuremap_dim = temp
        self.in_channels = int(round(temp)) * 4

        for idx in range(1, self.n):
            temp = self.featuremap_dim + self.additive_rate
            layers.append(self.BottleneckBlock(
                self.in_channels, int(round(temp)), 1,
                self.ps_shakedrop[idx]))
            self.featuremap_dim = temp
            self.in_channels = int(round(temp)) * 4

        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv_group_1(x)
        out = self.conv_group_2(out)
        out = self.conv_group_3(out)
        out = self.conv_group_4(out)
        out = self.final_group(out)
        return out

#==============CoarseToFineNet ==============

def _conv_bn_relu(in_ch, out_ch, kernel_size=3, stride=1, padding=1):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


def _spatial_size(value, name):
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return tuple(value)
    raise ValueError(f'{name} must be an int or [height, width], got {value}')


class CoarseToFineNet(nn.Module):
    """Dual-branch network with per-channel dynamic spatial attention.

    Detail branch  – preserves spatial resolution for fine-grained features.
    Context branch – aggressive down-sampling for coarse semantics.

    Each channel of the context output serves as a data-dependent spatial
    kernel. All context kernels query every detail channel of the same sample,
    and the summed responses produce per-channel spatial attention maps.
    """

    def __init__(self, cfg):
        super().__init__()
        num_classes = cfg['num_classes']
        stem_ch = cfg.get('stem_channels', 64)
        detail_chs = cfg.get('detail_channels', [128, 256])
        context_chs = cfg.get('context_channels', [128, 256])
        ctx_pool = cfg.get('context_pool_size', 5)
        refine_chs = cfg.get('refine_channels', [512])
        dropout = cfg.get('dropout', 0.5)

        # ---- shared stem ----
        self.stem = nn.Sequential(
            _conv_bn_relu(3, stem_ch, 3, stride=2, padding=1),
            _conv_bn_relu(stem_ch, stem_ch, 3, stride=1, padding=1),
        )

        # ---- detail branch (moderate down-sampling) ----
        detail_layers = []
        in_ch = stem_ch
        for ch in detail_chs:
            detail_layers.append(_conv_bn_relu(in_ch, ch))
            detail_layers.append(_conv_bn_relu(ch, ch))
            detail_layers.append(nn.MaxPool2d(2))
            in_ch = ch
        self.detail_branch = nn.Sequential(*detail_layers)

        # ---- context branch (aggressive down-sampling) ----
        context_layers = []
        in_ch = stem_ch
        for ch in context_chs:
            context_layers.append(_conv_bn_relu(in_ch, ch))
            context_layers.append(_conv_bn_relu(ch, ch))
            context_layers.append(nn.MaxPool2d(3, stride=2, padding=1))
            in_ch = ch
        context_layers.append(nn.AdaptiveAvgPool2d(ctx_pool))
        self.context_branch = nn.Sequential(*context_layers)

        # ---- refinement head ----
        refine_layers = []
        in_ch = detail_chs[-1]
        for ch in refine_chs:
            refine_layers.append(_conv_bn_relu(in_ch, ch))
            in_ch = ch
        refine_layers.append(nn.AdaptiveAvgPool2d(1))
        refine_layers.append(nn.Flatten())
        refine_layers.append(nn.Dropout(dropout))
        refine_layers.append(nn.Linear(in_ch, num_classes))
        self.refine_head = nn.Sequential(*refine_layers)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    @staticmethod
    def _dynamic_attention(detail, context, temperature=2.0):
        """Per-channel spatial attention via sample-wise dynamic convolution.

        Args:
            detail:  (B, C_detail, H, W) – fine-grained feature map
            context: (B, C_context, h, w) – each channel is a small conv kernel

        Returns:
            attention weights (B, C_detail, H, W) from a spatial softmax per
            detail channel.
        """
        B, C_detail, H, W = detail.shape
        C_context = context.shape[1]
        h, w = context.shape[2:]

        # Use every context channel as a query kernel for every detail channel
        # of the same sample, then sum the query responses. Centering prevents
        # ReLU-positive kernels from degenerating into simple local averaging.
        context = context - context.mean(dim=(-2, -1), keepdim=True)
        context_kernel = context.sum(dim=1, keepdim=True)
        context_kernel = context_kernel / math.sqrt(max(C_context * h * w, 1))

        # Grouped depthwise conv over the whole batch at once. Each sample has
        # one dynamic kernel, repeated across all of its detail channels.
        detail_flat = detail.reshape(1, B * C_detail, H, W)
        kernel = context_kernel.repeat_interleave(C_detail, dim=0)
        response = F.conv2d(detail_flat, kernel,
                            padding=(h // 2, w // 2),
                            groups=B * C_detail)

        # trim to match detail spatial size (when h or w is even)
        response = response[:, :, :H, :W]
        response = response.reshape(B, C_detail, H, W)
        response = response - response.mean(dim=(-2, -1), keepdim=True)
        response_std = response.std(dim=(-2, -1), keepdim=True,
                                    unbiased=False)
        response = response / response_std.clamp_min(1e-6)
        response = response / temperature

        attn = F.softmax(response.flatten(2), dim=-1).reshape(B, C_detail, H, W)
        # Keep multiplicative gating near the original feature scale.
        return attn * (H * W)

    @staticmethod
    def _dynamic_attention_v2(detail, context, head_reduce, channel_mix,
                              temperature=2.0):
        """Multi-head dynamic convolution driven by context channels.

        Each context channel is treated as one head-specific spatial kernel.
        For every head, the dynamic spatial kernel is combined with a learned
        1x1 channel projection that maps C detail channels to C / heads
        channels. Head logits are concatenated back to C channels, mixed by a
        1x1 convolution, and converted to spatial attention weights.
        """
        B, C_detail, H, W = detail.shape
        heads = context.shape[1]
        h, w = context.shape[2:]

        if C_detail % heads != 0:
            raise ValueError(
                f'detail channels ({C_detail}) must be divisible by '
                f'context heads ({heads}) for dynamic_attention_v2'
            )
        invalid_reduce = (
            head_reduce.in_channels != C_detail or
            head_reduce.out_channels != C_detail
        )
        if invalid_reduce:
            raise ValueError('head_reduce must be a 1x1 conv with C -> C')

        channels_per_head = C_detail // heads
        context = context - context.mean(dim=(-2, -1), keepdim=True)
        context = context / math.sqrt(max(C_detail * h * w, 1))

        reduce_weight = head_reduce.weight.reshape(
            heads, channels_per_head, C_detail, 1, 1)
        dynamic_kernel = (
            reduce_weight.unsqueeze(0) *
            context[:, :, None, None, :, :]
        )
        dynamic_kernel = dynamic_kernel.reshape(
            B * C_detail, C_detail, h, w)

        detail_flat = detail.reshape(1, B * C_detail, H, W)
        response = F.conv2d(detail_flat, dynamic_kernel,
                            padding=(h // 2, w // 2), groups=B)

        logits = response[:, :, :H, :W].reshape(B, C_detail, H, W)
        logits = channel_mix(logits)
        logits = logits - logits.mean(dim=(-2, -1), keepdim=True)
        logits_std = logits.std(dim=(-2, -1), keepdim=True,
                                unbiased=False)
        logits = logits / logits_std.clamp_min(1e-6)
        logits = logits / temperature

        attn = F.softmax(logits.flatten(2), dim=-1).reshape(B, C_detail, H, W)
        return attn * (H * W)

    def forward(self, x):
        stem = self.stem(x)
        detail = self.detail_branch(stem)
        context = self.context_branch(stem)
        attn = self._dynamic_attention(detail, context)
        attended = detail * attn
        out = self.refine_head(attended)
        return out


#==============CoarseToFineNet V3 ==============

class ResidualBasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1,
                               bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

        if in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + residual)
        return out


class ResidualConvBlock(nn.Module):
    """Stack of residual CNN blocks used as the CNN/MLP-like stage."""

    def __init__(self, in_ch, out_ch, num_blocks=2):
        super().__init__()
        if num_blocks < 1:
            raise ValueError('num_blocks must be >= 1')

        layers = [ResidualBasicBlock(in_ch, out_ch)]
        layers.extend(ResidualBasicBlock(out_ch, out_ch)
                      for _ in range(num_blocks - 1))
        self.blocks = nn.Sequential(*layers)

    def forward(self, x):
        return self.blocks(x)


class ResidualDownsampleBranch(nn.Module):
    """Two conv layers plus pooling, with a matching residual shortcut."""

    def __init__(self, in_ch, out_ch, pool_kernel=2, pool_stride=2,
                 pool_padding=0, output_size=None):
        super().__init__()
        self.main = nn.Sequential(
            _conv_bn_relu(in_ch, out_ch),
            _conv_bn_relu(out_ch, out_ch),
            nn.MaxPool2d(pool_kernel, stride=pool_stride,
                         padding=pool_padding),
        )
        self.shortcut_pool = nn.MaxPool2d(pool_kernel, stride=pool_stride,
                                          padding=pool_padding)
        if in_ch != out_ch:
            self.shortcut_proj = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut_proj = nn.Identity()
        self.relu = nn.ReLU(inplace=True)
        self.output_pool = (
            nn.AdaptiveAvgPool2d(_spatial_size(output_size, 'output_size'))
            if output_size is not None else nn.Identity()
        )

    def forward(self, x):
        residual = self.shortcut_proj(self.shortcut_pool(x))
        out = self.main(x)
        return self.output_pool(self.relu(out + residual))


class ConvAttnBlock(nn.Module):
    """Residual detail/context branches followed by dynamic spatial attention."""

    def __init__(self, in_ch, detail_ch, context_ch, detail_size, context_size,
                 attention_version='v1', attention_scale_init=1.0,
                 attention_temperature=2.0):
        super().__init__()
        if attention_version not in {'v1', 'v2'}:
            raise ValueError(f'Unknown attention_version: {attention_version}')

        self.detail_branch = ResidualDownsampleBranch(
            in_ch, detail_ch, pool_kernel=2, pool_stride=2,
            output_size=detail_size)
        self.context_branch = ResidualDownsampleBranch(
            in_ch, context_ch, pool_kernel=3, pool_stride=2, pool_padding=1,
            output_size=context_size
        )
        self.attn_scale = nn.Parameter(
            torch.tensor(float(attention_scale_init)))
        self.attention_version = attention_version
        self.attention_temperature = attention_temperature
        if attention_version == 'v2':
            if detail_ch % context_ch != 0:
                raise ValueError(
                    f'detail_ch ({detail_ch}) must be divisible by '
                    f'context_ch ({context_ch}) for attention_version=v2'
                )
            self.head_reduce = nn.Conv2d(detail_ch, detail_ch, kernel_size=1,
                                         bias=False)
            self.channel_mix = nn.Conv2d(detail_ch, detail_ch, kernel_size=1,
                                         bias=False)
        else:
            self.head_reduce = None
            self.channel_mix = None

    def forward(self, x):
        detail = self.detail_branch(x)
        context = self.context_branch(x)
        if self.attention_version == 'v2':
            attn = CoarseToFineNet._dynamic_attention_v2(
                detail, context, self.head_reduce, self.channel_mix,
                temperature=self.attention_temperature)
        else:
            attn = CoarseToFineNet._dynamic_attention(
                detail, context, temperature=self.attention_temperature)
        attended = detail * attn
        return detail + self.attn_scale * attended


class CoarseToFineNetV3(nn.Module):
    """Alternates residual ConvBlocks with coarse-to-fine ConvAttnBlocks."""

    def __init__(self, cfg):
        super().__init__()
        stem_cfg = cfg['stem']
        head_cfg = cfg['head']
        stages_cfg = cfg['stages']
        stem_ch = stem_cfg['channels']

        self.stem = nn.Sequential(
            _conv_bn_relu(3, stem_ch, 3,
                          stride=stem_cfg.get('stride', 2), padding=1),
            ResidualBasicBlock(stem_ch, stem_ch),
        )

        stages = []
        in_ch = stem_ch
        for stage_cfg in stages_cfg:
            conv_ch = stage_cfg['conv_ch']
            stages.append(ResidualConvBlock(
                in_ch, conv_ch, stage_cfg['conv_blocks']))
            stages.append(ConvAttnBlock(
                conv_ch,
                detail_ch=stage_cfg['detail_ch'],
                context_ch=stage_cfg['context_ch'],
                detail_size=stage_cfg['detail_size'],
                context_size=stage_cfg['context_size'],
                attention_version=stage_cfg['attention_version'],
                attention_scale_init=stage_cfg['attention_scale_init'],
                attention_temperature=stage_cfg['attention_temperature'],
            ))
            in_ch = stage_cfg['detail_ch']
        self.stages = nn.Sequential(*stages)

        self.head = nn.Sequential(
            _conv_bn_relu(in_ch, head_cfg['channels'], kernel_size=1,
                          padding=0),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(head_cfg['dropout']),
            nn.Linear(head_cfg['channels'], cfg['num_classes']),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.stages(x)
        return self.head(x)


#===================Transfer Learning =================
_BACKBONE_BUILDERS = {
    'resnet18':     lambda w: models.resnet18(weights=w),
    'resnet34':     lambda w: models.resnet34(weights=w),
    'resnet50':     lambda w: models.resnet50(weights=w),
    'vgg16':        lambda w: models.vgg16(weights=w),
    'vgg19':        lambda w: models.vgg19(weights=w),
    'mobilenet_v2': lambda w: models.mobilenet_v2(weights=w),
    'mobilenet_v3_small': lambda w: models.mobilenet_v3_small(weights=w),
}


def _replace_head(model, num_classes):
    if hasattr(model, 'fc'):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif hasattr(model, 'classifier'):
        if isinstance(model.classifier, nn.Sequential):
            in_feat = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_feat, num_classes)
        else:
            model.classifier = nn.Linear(model.classifier.in_features, num_classes)


def build_model(config):
    cfg = config['model']

    if cfg['type'] == 'custom':
        return CustomCNN(cfg)

    if cfg['type'] == 'pyramidnet':
        return PyramidNet(
            depth=cfg.get('depth', 110),
            alpha=cfg.get('alpha', 270),
            num_classes=cfg['num_classes'],
            stem=cfg.get('stem', 'cifar'),
        )

    if cfg['type'] == 'coarse_to_fine':
        return CoarseToFineNet(cfg)

    if cfg['type'] == 'coarse_to_fine_v3':
        return CoarseToFineNetV3(cfg)

    if cfg['type'] == 'transfer':
        name = cfg['backbone']
        weights = 'IMAGENET1K_V1' if cfg.get('pretrained', True) else None
        model = _BACKBONE_BUILDERS[name](weights)

        if cfg.get('freeze_backbone'):
            for p in model.parameters():
                p.requires_grad = False

        _replace_head(model, cfg['num_classes'])
        return model

    raise ValueError(f"Unknown model type: {cfg['type']}")
