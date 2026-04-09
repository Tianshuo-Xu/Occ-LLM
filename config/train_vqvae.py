grad_max_norm = 35
print_freq = 10
max_epochs = 200
warmup_iters = 1000
return_len_ = 6

save_every_epochs = 5

multisteplr = False
multisteplr_config = dict(
    decay_t = [87 * 500],
    decay_rate = 0.1,
    warmup_t = warmup_iters,
    warmup_lr_init = 1e-6,
    t_in_epochs = False
)

start_frame = 0
mid_frame = 7
end_frame = 15
eval_length = end_frame-mid_frame

# load_from = 'outs/static_dynamic_vae_backinforward/epoch_66.pth'
load_from = ''
img_exist = True

optimizer = dict(
    optimizer=dict(
        type='AdamW',
        lr=5e-4,
        weight_decay=0.01,
    ),
)

# Update this path to your nuScenes dataset directory
# data_path = '/path/to/your/nuscenes'
data_path = './data/nuscenes'  # or use environment variable: os.getenv('NUSCENES_DATA_PATH', './data/nuscenes')


train_dataset_config = dict(
    type='nuScenesSceneDatasetLidar',
    data_path = data_path,
    return_len = return_len_, 
    offset = 0,
    imageset = './data/nuscenes_infos_train_temporal_v3_scene.pkl',  # Update this path
    img_exist = img_exist,
)
    
val_dataset_config = dict(
    type='nuScenesSceneDatasetLidar',
    data_path = data_path,
    return_len = return_len_, 
    offset = 0,
    imageset = './data/nuscenes_infos_val_temporal_v3_scene.pkl',  # Update this path
    img_exist = img_exist,
)

train_wrapper_config = dict(
    type='tpvformer_dataset_nuscenes',
    phase='train', 
)

val_wrapper_config = dict(
    type='tpvformer_dataset_nuscenes',
    phase='val', 
)

train_loader = dict(
    batch_size = 4,
    shuffle = True,
    num_workers = 4,
)

val_loader = dict(
    batch_size = 1,
    shuffle = False,
    num_workers = 1,
)   

loss = dict(
    type='MultiLoss',
    loss_cfgs=[
        dict(
            type='ReconLoss',
            weight=10.0,
            ignore_label=-100,
            use_weight=False,
            cls_weight=None,
            input_dict={
                'logits_static': 'logits_static',
                'labels_static': 'labels_static',
                'logits_dynamic': 'logits_dynamic',
                'labels_dynamic': 'labels_dynamic'
            }),
        dict(
            type='LovaszLoss',
            weight=1.0,
            input_dict={
                'logits_static': 'logits_static',
                'labels_static': 'labels_static',
                'logits_dynamic': 'logits_dynamic',
                'labels_dynamic': 'labels_dynamic'
            }),
        dict(
            type='VQVAEEmbedLoss',
            weight=1.0),
        ])

loss_input_convertion = dict(
    logits='logits',
    logits_static='logits_static',
    labels_static='labels_static',
    logits_dynamic='logits_dynamic',
    labels_dynamic='labels_dynamic',
    embed_loss='embed_loss'
)

_dim_ = 16
expansion = 8
base_channel = 32
n_e_ = 1024
z_channels = 32
model = dict(
    type = 'VAERes2D',
    encoder_cfg=dict(
        type='Encoder2D',
        ch = base_channel, 
        out_ch = base_channel, 
        ch_mult = (1,2,3), 
        num_res_blocks = 2,
        attn_resolutions = (50,), 
        dropout = 0.0, 
        resamp_with_conv = True, 
        in_channels = _dim_ * expansion,
        resolution = 200, 
        z_channels = base_channel, 
        double_z = False,
    ), 
    decoder_cfg=dict(
        type='Decoder2D',
        ch = base_channel, 
        out_ch = _dim_ * expansion, 
        ch_mult = (1,2,3), 
        num_res_blocks = 2,
        attn_resolutions = (50,), 
        dropout = 0.0, 
        resamp_with_conv = True, 
        in_channels = _dim_ * expansion,
        resolution = 200, 
        z_channels = base_channel, 
        give_pre_end = False
    ),
    num_classes=18,
    expansion=expansion, 
    vqvae_cfg=dict(
        type='VectorQuantizer',
        n_e = n_e_, 
        sane_index_shape = True,
        e_dim = base_channel, 
        beta = 1., 
        z_channels = base_channel, 
        use_voxel=False))

shapes = [[200, 200], [100, 100], [50, 50], [25, 25]]

unique_label = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
label_mapping = "./config/label_mapping/nuscenes-occ.yaml"