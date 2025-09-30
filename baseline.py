import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"
# import peft

import torch
# import diffusers
from diffusers import FluxPipeline
from typing import Union, Optional, List, Dict, Any, Callable
import numpy as np
import inspect
import random
import yaml
import json
from diffusers.utils import is_torch_xla_available, replace_example_docstring
from diffusers.pipelines.flux.pipeline_output import FluxPipelineOutput
# from a3d_scheduler import A3DFluxScheduler
from huggingface_hub import hf_hub_download

from skimage.io import imsave


from pipeline.utils import logger, TMP_DIR, OUT_DIR
from pipeline.utils import lrm_reconstruct, isomer_reconstruct, preprocess_input_image

import torch
import torchvision
from torch.nn import functional as F

# for reconstruction model
from omegaconf import OmegaConf
from models.lrm.utils.train_util import instantiate_from_config
from models.lrm.utils.render_utils import rotate_x, rotate_y
# 
from utils.tool import get_background
# for florence2
from transformers import AutoProcessor, AutoModelForCausalLM, AutoTokenizer
from models.llm.llm import load_llm_model, get_llm_response

from pipeline.custom_pipelines import FluxPriorReduxPipeline, FluxControlNetImg2ImgPipeline, FluxImg2ImgPipeline
from diffusers import FluxPipeline, DiffusionPipeline, EulerAncestralDiscreteScheduler, FluxTransformer2DModel
from diffusers.models.controlnets.controlnet_flux import FluxMultiControlNetModel, FluxControlNetModel
from diffusers.schedulers import FlowMatchHeunDiscreteScheduler
from huggingface_hub import hf_hub_download

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def convert_flux_pipeline(exist_flux_pipe, target_pipe, **kwargs):
    new_pipe = target_pipe(
        scheduler = exist_flux_pipe.scheduler,
        vae = exist_flux_pipe.vae,
        text_encoder = exist_flux_pipe.text_encoder,
        tokenizer = exist_flux_pipe.tokenizer,
        text_encoder_2 = exist_flux_pipe.text_encoder_2,
        tokenizer_2 = exist_flux_pipe.tokenizer_2,
        transformer = exist_flux_pipe.transformer,
        **kwargs
    )
    return new_pipe

def create_pipe(config_path):
    with open(config_path, 'r') as config_file:
        config_ = yaml.load(config_file, yaml.FullLoader)

    dtype_ = {
        'fp8': torch.float8_e4m3fn,
        'bf16': torch.bfloat16,
        'fp16': torch.float16,
        'fp32': torch.float32
    }
    
    # init flux_pipeline
    logger.info('==> Loading Flux model ...')
    flux_device = config_['flux'].get('device', 'cpu')
    flux_base_model_pth = config_['flux'].get('base_model', None)
    flux_dtype = config_['flux'].get('dtype', 'bf16')
    flux_controlnet_pth = config_['flux'].get('controlnet', None)
    flux_lora_pth = config_['flux'].get('lora', None)
    flux_redux_pth = config_['flux'].get('redux', None)


    if flux_base_model_pth.endswith('safetensors'):
        flux_pipe = FluxImg2ImgPipeline.from_single_file(flux_base_model_pth, torch_dtype=dtype_[flux_dtype], )
    else:
        flux_pipe = FluxImg2ImgPipeline.from_pretrained(flux_base_model_pth, torch_dtype=dtype_[flux_dtype])

    flux_pipe.scheduler = FlowMatchHeunDiscreteScheduler.from_config(flux_pipe.scheduler.config)

    # load lora weights
    if not os.path.exists(flux_lora_pth):
        flux_lora_pth = hf_hub_download(repo_id="LTT/Kiss3DGen", filename="rgb_normal.safetensors", repo_type="model")
    flux_pipe.load_lora_weights(flux_lora_pth)
    flux_pipe.to(device=flux_device)

    flux_redux_pipe = None
    if flux_redux_pth is not None:
        flux_redux_pipe = FluxPriorReduxPipeline.from_pretrained(flux_redux_pth, torch_dtype=torch.bfloat16, )
        flux_redux_pipe.text_encoder = flux_pipe.text_encoder
        flux_redux_pipe.text_encoder_2 = flux_pipe.text_encoder_2
        flux_redux_pipe.tokenizer = flux_pipe.tokenizer
        flux_redux_pipe.tokenizer_2 = flux_pipe.tokenizer_2

        flux_redux_pipe.to(device=flux_device)

    logger.warning(f"GPU memory allocated after load flux model on {flux_device}: {torch.cuda.memory_allocated(device=flux_device) / 1024**3} GB")
    return flux_pipe, flux_redux_pipe

def create_llm(config_path):

    with open(config_path, 'r') as config_file:
        config_ = yaml.load(config_file, yaml.FullLoader)
    # load llm
    llm_configs = config_.get('llm', None)
    if llm_configs is not None:
        logger.info('==> Loading LLM ...')
        llm_device = llm_configs.get('device', 'cpu')
        llm, llm_tokenizer = load_llm_model(llm_configs['base_model'])
        llm.to(llm_device)
        logger.warning(f"GPU memory allocated after load llm model on {llm_device}: {torch.cuda.memory_allocated(device=llm_device) / 1024**3} GB")
    else:
        llm, llm_tokenizer = None, None
    return llm, llm_tokenizer

def get_detailed_prompt(llm_model, llm_tokenizer, prompt, seed=None):
    if llm_model is not None:
        detailed_prompt = get_llm_response(llm_model, llm_tokenizer, prompt, seed=seed)

        logger.info(f"LLM refined prompt result: \"{detailed_prompt}\"")
        return detailed_prompt
    return prompt

def generate_multiview(pipeline, image, prompt, device, seed=None, num_inference_steps=20):
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
    else:
        generator = torch.Generator(device=device)
    hparam_dict = {
        'prompt': 'A grid of 2x4 multi-view image, elevation 5. White background.',
        'prompt_2': ' '.join(['A grid of 2x4 multi-view image, elevation 5. White background.', prompt]),
        # 'prompt': ' '.join(['A grid of 2x4 multi-view image, elevation 5. White background.', prompt]),
        # 'prompt': 'A grid of 2x4 multi-view image, elevation 5. White background. dog',
        'image': image,
        'strength': 1.0,
        'num_inference_steps': num_inference_steps,
        'guidance_scale': 3.5,
        'num_images_per_prompt': 1,
        'width': 2048,
        'height': 1024,
        'output_type': 'np',
        'generator': generator,
        'joint_attention_kwargs': {"scale": 1.0}
    }
    
    mv_image = pipeline(**hparam_dict).images[0]

    return mv_image

def create_prompts_for_distillation():
    prompts = [
        "ant animal", "crab animal", "beetle animal", "lobster animal", "ant colony", "crab warrior", "insect creature",
        "bicycle", "motorcycle", "tandem bike", "electric scooter", "mountain bicycle", "racing motorcycle", "vintage bike",
        "bird animal", "dinosaur animal", "eagle animal", "raptor dinosaur", "prehistoric creature", "feathered dinosaur", "flightless bird",
        "car", "carriage", "sports car", "horse carriage", "vintage car", "electric car", "royal carriage",
        "dwarf", "minotaur", "elf warrior", "orc brute", "stone dwarf", "labyrinth minotaur", "fantasy hero",
        "gopher animal", "kangaroo animal", "prairie dog", "wallaby animal", "burrowing rodent", "jumping marsupial", "outback wildlife",
        "horse animal", "horse skeleton", "war horse", "zombie horse", "wild stallion", "skeleton rider", "equestrian statue",
        "animal", "lego animal", "toy animal", "blocky creature", "pixel animal", "plush animal", "cartoon animal",
        "magnolia tree", "sakura tree", "cherry blossom", "flowering tree", "magnolia blossom", "spring orchard", "petal shower",
        "space marine", "ww2 soldier", "futuristic soldier", "battle armor marine", "trench soldier", "galactic trooper", "historic infantry",
        "mermaid", "seahorse", "underwater princess", "ocean creature", "aquatic fairy", "coral reef scene", "mythic sea being",
        "man standing", "robot standing", "woman standing", "android standing", "silhouette standing", "cyborg figure", "person posing",
        "atakebune ship", "modern yacht", "samurai warship", "luxury yacht", "wooden galleon", "harbor marina", "sailing catamaran",
        "gothic cathedral", "hindu temple", "baroque cathedral", "buddhist temple", "stone sanctuary", "ancient shrine", "spiritual monument",
        "chair", "gothic throne, royal", "rocking chair", "wooden throne", "ornate seat", "velvet armchair", "royal dais",

        # new rows
        "dragon", "phoenix", "wyvern", "firebird", "mythic serpent", "storm dragon", "reborn bird",
        "desert", "oasis", "sand dunes", "camel caravan", "mirage", "ancient ruins", "palms by water",
        "volcano", "glacier", "lava eruption", "iceberg", "frozen volcano", "crystal cave", "molten core",
        "pirate", "ninja", "corsair", "samurai", "masked assassin", "treasure hunter", "shadow fighter",
        "robot dog", "cyber cat", "android wolf", "mechanical fox", "AI pet", "metal creature", "digital beast",
        "wizard", "witch", "sorcerer", "enchantress", "dark mage", "spellcaster", "arcane scholar",
        "forest", "city", "enchanted woods", "futuristic skyline", "urban jungle", "abandoned ruins", "neon streets",
        "spaceship", "submarine", "starfighter", "deep-sea vessel", "alien cruiser", "steampunk airship", "exploration pod",
        "giant", "titan", "colossus", "stone golem", "mountain giant", "sky behemoth", "ancient guardian",
        "sun", "moon", "solar flare", "crescent moon", "lunar eclipse", "rising dawn", "cosmic sphere",

        # 10 more
        "castle", "fortress", "royal palace", "stone citadel", "haunted castle", "desert stronghold", "floating fortress",
        "lion", "tiger", "panther", "saber-tooth cat", "jungle predator", "mythic chimera", "golden lion",
        "river", "waterfall", "flowing stream", "mountain spring", "jungle river", "crystal falls", "underground river",
        "knight", "samurai warrior", "armored knight", "dark templar", "holy crusader", "ronin warrior", "paladin",
        "robot", "alien", "cyborg overlord", "extraterrestrial invader", "android worker", "bio-mechanical hybrid", "synthetic drone",
        "train", "airplane", "bullet train", "vintage steam engine", "cargo plane", "hot air balloon", "zeppelin",
        "apple", "orange", "giant apple", "sliced orange", "fruit basket", "candied fruit", "alien fruit",
        "mountain", "canyon", "snowy peak", "desert canyon", "volcanic ridge", "misty mountain", "stone cliffs",
        "warrior", "monk", "battle fighter", "shaolin monk", "arena gladiator", "peaceful hermit", "street brawler",
        "book", "scroll", "ancient tome", "digital ebook", "magical grimoire", "lost manuscript", "library codex",
    ]
    # objname -> 
    template = ""
    return {
        prompt: template
        for prompt in prompts
    }

if __name__ == "__main__":
    # seed = 121
    seed = None
    # seed_everything(seed)

    device = "cuda:0"
    image = torch.zeros((1, 3, 1024, 2048), dtype=torch.float32, device=device)
    print(f"creating pipe...")
    pipe, flux_redux_pipe = create_pipe(config_path='./pipeline/pipeline_config/default.yaml')
    print(f"pipe = {pipe}")

    print(f"pipe created")
    with open(f"another_590_realistic_prompts_seed_121.json", "r", encoding="utf-8") as f:
        prompts = json.load(f)

    for key, prompt in list(prompts.items())[473:]: #prompts.items():
        out = generate_multiview(
            # flux_pipe, 
            pipe,
            image, 
            prompt,
            device, 
            seed=seed, 
            num_inference_steps=20
        )
        image = np.array(out)
        print(key, prompt)

        # === for FLUX text-to-img pipeline =======
        # generator = torch.Generator(device=device).manual_seed(seed)
        # num_inference_steps = 20
        # hparam_dict = {
        #     "prompt": prompt,
        #     'num_inference_steps': num_inference_steps,
        #     'guidance_scale': 3.5,
        #     'width': 2048,
        #     'height': 1024,
        #     'generator': generator,
        # }
        # out = pipe(
        #     **hparam_dict
        # )
        # image = np.array(out[0][0])
        # ==========================================
        
        image = image.astype(np.float32)
        image = 255 * (image - image.min()) / (image.max() - image.min())
        imsave(f"output/flux_extended_realistic_propmpts_no_seed/{key}.png", image.astype(np.uint8))
