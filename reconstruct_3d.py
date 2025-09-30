import torch
import torchvision
from einops import rearrange
from PIL import Image
import time
import os
import yaml
import numpy as np
import random
import uuid

from pipeline.utils import isomer_reconstruct, lrm_reconstruct
from pipeline.utils import logger, TMP_DIR, OUT_DIR
from utils.tool import get_background
from omegaconf import OmegaConf
from models.lrm.utils.train_util import instantiate_from_config
from huggingface_hub import hf_hub_download
from skimage.io import imread


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

def create_recon_model(config_path): 
    with open(config_path, 'r') as config_file:
        config_ = yaml.load(config_file, yaml.FullLoader)

    # load reconstruction model
    logger.info('==> Loading reconstruction model ...')
    recon_device = config_['reconstruction'].get('device', 'cpu')
    recon_model_config = OmegaConf.load(config_['reconstruction']['model_config'])
    recon_model = instantiate_from_config(recon_model_config.model_config)
    model_ckpt_path = config_['reconstruction']['base_model']
    if not os.path.exists(model_ckpt_path):
        model_ckpt_path = hf_hub_download(repo_id="LTT/PRM", filename="final_ckpt.ckpt", repo_type="model")
    state_dict = torch.load(model_ckpt_path, map_location='cpu')['state_dict']
    state_dict = {k[14:]: v for k, v in state_dict.items() if k.startswith('lrm_generator.')}
    recon_model.load_state_dict(state_dict, strict=True)
    recon_model.to(recon_device)
    recon_model.init_flexicubes_geometry(recon_device, fovy=50.0)
    recon_model.eval()
    logger.warning(f"GPU memory allocated after load reconstruction model on {recon_device}: {torch.cuda.memory_allocated(device=recon_device) / 1024**3} GB")
    return recon_model, recon_model_config

def reconstruct_3d_bundle_image( 
    image, 
    recon_model,
    recon_model_config,
    *,
    uuid,
    lrm_render_radius=4.15, 
    isomer_radius=4.5, 
    reconstruction_stage1_steps=0,
    reconstruction_stage2_steps=20,
    save_intermediate_results=True,
    device='cuda'):
    recon_device = device
    """
    image: torch.Tensor, range [0., 1.], (3, 1024, 2048)
    """
    # recon_device = self.config['reconstruction'].get('device', 'cpu')

    # split rgb and normal
    images = rearrange(image, 'c (n h) (m w) -> (n m) c h w', n=2, m=4) # (3, 1024, 2048) -> (8, 3, 512, 512)
    rgb_multi_view, normal_multi_view = images.chunk(2, dim=0)
    multi_view_mask = get_background(normal_multi_view).to(recon_device)
    print(f'shape images: {images.shape}')
    # breakpoint()
    rgb_multi_view = rgb_multi_view.to(recon_device) * multi_view_mask + (1 - multi_view_mask)
    end = time.time()
    vertices, faces, lrm_multi_view_normals, lrm_multi_view_rgb, lrm_multi_view_albedo = \
    lrm_reconstruct(recon_model, recon_model_config.infer_config,
                    rgb_multi_view.unsqueeze(0).to(recon_device), name=uuid, 
                    input_camera_type='kiss3d', render_3d_bundle_image=save_intermediate_results,
                    render_azimuths=[0, 90, 180, 270],
                    render_radius=lrm_render_radius)
    print(f'lrm_reconstruct time: {time.time() - end}')
    if save_intermediate_results:
        recon_3D_bundle_image = torchvision.utils.make_grid(torch.cat([lrm_multi_view_rgb.cpu(), (lrm_multi_view_normals.cpu() + 1) / 2], dim=0), nrow=4, padding=0).unsqueeze(0) # range [0, 1]        
        torchvision.utils.save_image(recon_3D_bundle_image, os.path.join(TMP_DIR, f'{uuid}_lrm_recon_3d_bundle_image.png'))

    recon_mesh_paths = [os.path.join(TMP_DIR, f"{uuid}_isomer_recon_mesh.glb"), os.path.join(TMP_DIR, f"{uuid}_isomer_recon_mesh.obj")]
    
    return isomer_reconstruct(rgb_multi_view=rgb_multi_view,
                                normal_multi_view=normal_multi_view,
                                multi_view_mask=multi_view_mask,
                                vertices=vertices,
                                faces=faces,
                                save_paths=recon_mesh_paths,
                                radius=isomer_radius,
                                reconstruction_stage1_steps=int(reconstruction_stage1_steps),
                                reconstruction_stage2_steps=int(reconstruction_stage2_steps)
    )

def main():
    pass


if __name__ == "__main__":
    seed = 55
    seed_everything(seed)
    recon_model, recon_model_config = create_recon_model(config_path='./pipeline/pipeline_config/default.yaml')

    image = imread('chair_throne_image_A_2.png')
    image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.

    with torch.no_grad():
        out_path = reconstruct_3d_bundle_image(
            image, 
            recon_model,
            recon_model_config,
            uuid=uuid.uuid4(),
            lrm_render_radius=4.15, 
            # isomer_radius=4.5, 
            isomer_radius=4.2,
            reconstruction_stage1_steps=0,
            # reconstruction_stage2_steps=20,
            reconstruction_stage2_steps=50,
            save_intermediate_results=True,
            device='cuda:0'
        )

    print(out_path)