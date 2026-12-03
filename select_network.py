from network_WMamba import WMamba


def define_G(opt):
    net_opt = opt['netG']
    if net_opt['net_type'] != 'wmamba':
        raise NotImplementedError('Network [{}] is not defined.'.format(net_opt['net_type']))
    return WMamba(
        in_chans=net_opt['in_chans'],
        embed_dim=net_opt['embed_dim'],
        ablation=opt.get('ablation') or 'dual_wavelet',
    )
