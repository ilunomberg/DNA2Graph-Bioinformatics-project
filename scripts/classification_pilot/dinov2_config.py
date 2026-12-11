"""Views and model variants shared by the DINOv2 experiment stages."""

REVISION = '7764ea0f912e53c92e82eb78a2a1631e92725fc8'
CHECKPOINT = 'dinov2_vits14_pretrain.pth'
WIDTH, BATCH = 384, 24
VIEWS = {'whole': ('whole', 224), 'tight': ('tight', 224), 'wide': ('wide', 224), 'whole336': ('whole', 336)}
FEATURES = {
    'whole': ('whole_cls',),
    'whole_trace': ('whole_cls', 'whole_trace'),
    'whole_tight': ('whole_cls', 'tight_cls'),
    'whole_trace_tight': ('whole_cls', 'whole_trace', 'tight_cls'),
    'three_views': ('whole_cls', 'tight_cls', 'wide_cls'),
    'three_views_trace': ('whole_cls', 'whole_trace', 'tight_cls', 'wide_cls'),
    'whole336': ('whole336_cls',),
    'whole336_trace': ('whole336_cls', 'whole336_trace'),
    'whole_trace_tight_graph': ('whole_cls', 'whole_trace', 'tight_cls', 'compact_graph'),
}
ADAPTED = 'last2_trace_tight'
