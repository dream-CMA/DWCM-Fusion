import torch
import torch.nn as nn
import torch.nn.functional as F


def infrared_saliency(image_ir):
    local_mean = F.avg_pool2d(image_ir, 41, stride=1, padding=20,
                              count_include_pad=False)
    contrast = torch.relu(image_ir - local_mean)
    gate = ((contrast - 0.04) / 0.10).clamp(0, 1)
    gate = F.max_pool2d(gate, 9, stride=1, padding=4)
    return F.avg_pool2d(gate, 9, stride=1, padding=4,
                        count_include_pad=False)


class L_Grad(nn.Module):
    def __init__(self):
        super(L_Grad, self).__init__()
        self.sobelconv=Sobelxy()

    def forward(self, image_A, image_B, image_fused):
        gradient_A = self.sobelconv(image_A)
        gradient_B = self.sobelconv(image_B)
        gradient_fused = self.sobelconv(image_fused)
        gradient_joint = torch.maximum(gradient_A, gradient_B)
        Loss_gradient = F.l1_loss(gradient_fused, gradient_joint)
        return Loss_gradient

class Sobelxy(nn.Module):
    def __init__(self):
        super(Sobelxy, self).__init__()
        kernelx = [[-1, 0, 1],
                  [-2,0 , 2],
                  [-1, 0, 1]]
        kernely = [[1, 2, 1],
                  [0,0 , 0],
                  [-1, -2, -1]]
        kernelx = torch.FloatTensor(kernelx).unsqueeze(0).unsqueeze(0)
        kernely = torch.FloatTensor(kernely).unsqueeze(0).unsqueeze(0)
        self.register_buffer('weightx', kernelx)
        self.register_buffer('weighty', kernely)
    def forward(self,x):
        sobelx=F.conv2d(x, self.weightx, padding=1)
        sobely=F.conv2d(x, self.weighty, padding=1)
        return torch.abs(sobelx)+torch.abs(sobely)

class L_Intensity(nn.Module):
    def __init__(self):
        super(L_Intensity, self).__init__()

    def forward(self, image_A, image_B, image_fused, gate, glare_drop):
        intensity_joint = image_B + gate * torch.relu(image_A - image_B) - glare_drop
        Loss_intensity = F.l1_loss(image_fused, intensity_joint)
        return Loss_intensity

class L_Frequency(nn.Module):
    def __init__(self):
        super(L_Frequency, self).__init__()

    def dwt(self, x):
        # Haar wavelet decomposition
        x01 = x[:, :, 0::2, :] / 2
        x02 = x[:, :, 1::2, :] / 2

        x1 = x01[:, :, :, 0::2]
        x2 = x02[:, :, :, 0::2]
        x3 = x01[:, :, :, 1::2]
        x4 = x02[:, :, :, 1::2]

        LL = x1 + x2 + x3 + x4
        HL = -x1 - x2 + x3 + x4
        LH = -x1 + x2 - x3 + x4
        HH = x1 - x2 - x3 + x4

        return LL, HL, LH, HH

    @staticmethod
    def max_abs_select(a, b):
        mask = torch.abs(a) >= torch.abs(b)
        return torch.where(mask, a, b)

    def forward(self, image_A, image_B, image_fused, gate, glare_drop):

        # DWT decomposition
        f_LL, f_HL, f_LH, f_HH = self.dwt(image_fused)

        a_LL, a_HL, a_LH, a_HH = self.dwt(image_A)
        b_LL, b_HL, b_LH, b_HH = self.dwt(image_B)

        # Preserve visible background and use infrared only at salient regions.
        gate_LL = F.avg_pool2d(gate, 2, stride=2)
        target_LL = b_LL + gate_LL * torch.relu(a_LL - b_LL)
        target_LL = target_LL - 2 * F.avg_pool2d(glare_drop, 2, stride=2)

        loss_low = F.l1_loss(
            f_LL,
            target_LL
        )

        # High-frequency targets:
        # retain coefficients with larger absolute response
        target_HL = self.max_abs_select(a_HL, b_HL)
        target_LH = self.max_abs_select(a_LH, b_LH)
        target_HH = self.max_abs_select(a_HH, b_HH)

        loss_HL = F.l1_loss(f_HL, target_HL)
        loss_LH = F.l1_loss(f_LH, target_LH)
        loss_HH = F.l1_loss(f_HH, target_HH)

        loss_high = (
            loss_HL +
            loss_LH +
            loss_HH
        ) / 3.0

        loss_freq = loss_low + loss_high

        return loss_freq


class L_FusionVIF(nn.Module):
    """Differentiable Han 2013 fusion VIF used by the evaluation script."""
    def __init__(self):
        super().__init__()
        self.register_buffer('weights', torch.tensor([1.0, 0.0, 0.15, 1.0]) / 2.15)

    @staticmethod
    def gaussian_kernel(size, sigma, image):
        radius = size // 2
        axis = torch.arange(-radius, radius + 1, device=image.device,
                            dtype=image.dtype)
        yy, xx = torch.meshgrid(axis, axis, indexing='ij')
        kernel = torch.exp(-(xx.square() + yy.square()) / (2.0 * sigma ** 2))
        return (kernel / kernel.sum()).view(1, 1, size, size)

    @staticmethod
    def valid_filter(image, kernel):
        return F.conv2d(image, kernel)

    def information_terms(self, reference, distorted):
        reference = reference * 255.0
        distorted = distorted * 255.0
        numerators, denominators, gains = [], [], []
        noise = 0.005 * 255.0 * 255.0

        for scale in range(1, 5):
            size = 2 ** (5 - scale) + 1
            window = self.gaussian_kernel(size, size / 5.0, reference)
            if scale > 1:
                reference = self.valid_filter(reference, window)[:, :, ::2, ::2]
                distorted = self.valid_filter(distorted, window)[:, :, ::2, ::2]

            mean_ref = self.valid_filter(reference, window)
            mean_dist = self.valid_filter(distorted, window)
            var_ref = (self.valid_filter(reference.square(), window)
                       - mean_ref.square()).clamp_min(0)
            var_dist = (self.valid_filter(distorted.square(), window)
                        - mean_dist.square()).clamp_min(0)
            covariance = (self.valid_filter(reference * distorted, window)
                          - mean_ref * mean_dist)

            gain = covariance / (var_ref + 1e-10)
            residual = var_dist - gain * covariance
            flat_ref = var_ref < 1e-10
            flat_dist = var_dist < 1e-10
            negative_gain = gain < 0
            gain = torch.where(flat_ref | flat_dist | negative_gain,
                               torch.zeros_like(gain), gain)
            residual = torch.where(flat_ref | negative_gain, var_dist, residual)
            residual = torch.where(flat_dist, torch.zeros_like(residual), residual)
            residual = residual.clamp_min(1e-10)

            numerators.append(torch.log10(
                1 + gain.square() * var_ref / (residual + noise)))
            denominators.append(torch.log10(1 + var_ref / noise))
            gains.append(gain)
        return numerators, denominators, gains

    def forward(self, infrared, visible, fused):
        ir_num, ir_den, ir_gain = self.information_terms(infrared, fused)
        vi_num, vi_den, vi_gain = self.information_terms(visible, fused)
        scores = []
        for scale in range(4):
            select_ir = ir_gain[scale] < vi_gain[scale]
            numerator = torch.where(select_ir, ir_num[scale], vi_num[scale])
            denominator = torch.where(select_ir, ir_den[scale], vi_den[scale])
            score = ((numerator + 1e-7).flatten(1).sum(1)
                     / ((denominator + 1e-7).flatten(1).sum(1) + 1e-15))
            scores.append(score)
        vif = torch.stack(scores, dim=1)
        return 1.0 - (vif * self.weights).sum(1).mean()

def int_loss (fused_result,input_ir,input_vi):
    ir_loss=torch.mean(torch.square(fused_result-input_ir))
    vi_loss=torch.mean(torch.square(fused_result-input_vi))
    return ir_loss+vi_loss

class fusion_loss_vif(nn.Module):
    def __init__(
        self,
        ablation='full',
        use_freq_loss=False,
        lambda_freq=0.5,
        lambda_vif=0.1
    ):
        super(fusion_loss_vif, self).__init__()

        if ablation == 'no_freq_loss' and use_freq_loss:
            raise ValueError('no_freq_loss requires use_freq_loss=False')
        self.ablation = ablation
        self.use_freq_loss = use_freq_loss
        self.lambda_freq = lambda_freq
        self.lambda_vif = lambda_vif

        self.L_Grad = L_Grad()
        self.L_Inten = L_Intensity()
        self.L_Freq = L_Frequency()
        self.L_VIF = L_FusionVIF()

        print('[Loss] ablation mode: {}'.format(self.ablation))
        print(
            '[Loss] frequency loss: {}, lambda_freq={}'.format(
                self.use_freq_loss,
                self.lambda_freq
            )
        )

    @staticmethod
    def map_loss(prediction, target, pixel_weight=None):
        bce = F.binary_cross_entropy(prediction, target, reduction='none')
        if pixel_weight is not None:
            positive = target * pixel_weight
            negative = 1 - target
            positive_loss = (bce * positive).sum() / positive.sum().clamp_min(1)
            negative_loss = (bce * negative).sum() / negative.sum().clamp_min(1)
            bce = torch.where(positive.sum() > 0, (positive_loss + negative_loss) / 2,
                              negative_loss)
        else:
            bce = bce.mean()
        intersection = (prediction * target).sum()
        dice = 1 - (2 * intersection + 1) / (
            prediction.sum() + target.sum() + 1)
        return bce + dice

    def forward(self, image_A, image_B, base, output, object_mask,
                object_weight, road_prior, glare_pred, object_pred,
                has_labels):
        gate = infrared_saliency(image_A)
        visible_low = F.avg_pool2d(image_B, 17, stride=1, padding=8,
                                   count_include_pad=False)
        infrared_low = F.avg_pool2d(image_A, 17, stride=1, padding=8,
                                    count_include_pad=False)
        contrast = (visible_low - infrared_low - 0.02).relu()
        glare_candidate = ((visible_low - 0.38) / 0.18).clamp(0, 1)
        glare_candidate = glare_candidate * (contrast / 0.18).clamp(0, 1)
        glare_target = glare_candidate
        glare_region = glare_candidate * road_prior * (1 - object_mask)
        glare_drop = (0.75 * glare_candidate *
                      (visible_low - infrared_low).relu() * road_prior *
                      (1 - object_mask)).clamp(max=0.12)
        base_target = image_B + gate * (image_A - image_B).relu()
        final_target = base_target - glare_drop

        loss_int_base = 10 * self.L_Inten(
            image_A, image_B, base, gate, torch.zeros_like(glare_drop))
        loss_grad_base = self.L_Grad(image_A, image_B, base)
        loss_freq_base = base.new_zeros(())
        if self.use_freq_loss:
            loss_freq_base = self.L_Freq(
                image_A, image_B, base, gate, torch.zeros_like(glare_drop))
        loss_base = loss_int_base + loss_grad_base
        if self.use_freq_loss:
            loss_base = loss_base + self.lambda_freq * loss_freq_base

        output_low = F.avg_pool2d(output, 9, stride=1, padding=4,
                                  count_include_pad=False)
        target_low = F.avg_pool2d(final_target, 9, stride=1, padding=4,
                                  count_include_pad=False)
        loss_glare = ((output_low - target_low).abs() * glare_region).sum()
        loss_glare = loss_glare / (glare_region.sum() + 1e-6)
        loss_grad_final = self.L_Grad(image_A, image_B, output)
        loss_final = 2.0 * loss_glare + 0.5 * loss_grad_final

        loss_glare_map = self.map_loss(glare_pred, glare_target,
                                       torch.ones_like(glare_target))
        loss_object = ((output - base_target).abs() * object_weight).sum()
        loss_object = loss_object / (object_weight.sum() + 1e-6)
        loss_object_map = output.new_zeros(())
        valid = has_labels.flatten() > 0.5
        if valid.any():
            prediction = object_pred[valid]
            target_mask = object_mask[valid]
            loss_object_map = self.map_loss(
                prediction, target_mask, object_weight[valid].clamp_min(1))
        loss_heads = (0.1 * loss_glare_map +
                      0.2 * loss_object_map +
                      0.5 * loss_object)

        loss_vif = self.L_VIF(image_A, image_B, output)
        fusion_loss = loss_base + loss_final + loss_heads
        fusion_loss = fusion_loss + self.lambda_vif * loss_vif

        components = {
            'Base_loss': loss_base,
            'Base_int_loss': loss_int_base,
            'Base_grad_loss': loss_grad_base,
            'Base_freq_loss': loss_freq_base,
            'Final_loss': loss_final,
            'Final_grad_loss': loss_grad_final,
            'Glare_loss': loss_glare,
            'Glare_map_loss': loss_glare_map,
            'Object_loss': loss_object,
            'Object_map_loss': loss_object_map,
            'VIF_loss': loss_vif,
        }
        return fusion_loss, components
