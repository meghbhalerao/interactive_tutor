import torch.nn as nn
import torch 

from transformers import AutoProcessor, AutoModelForImageTextToText
import torch


class PassiveClassifier(nn.Module):
    def __init__(self, num_classes: int, feature_dim: int):
        super().__init__()
        self.linear = nn.Linear(feature_dim, num_classes, bias=False)

    def forward(self, features: torch.Tensor):
        return self.linear(features)


class PassiveClassifierVLM(nn.Module):
    def __init__(
        self,
        model_id="allenai/Molmo2-8B",
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map="cuda",  # pass args.device ("cuda" or "cpu") here
        video_path=None,
        prompt_path=None,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        max_new_tokens=2048,
    ):
        super().__init__()

        # assert video_path is not None, "Video path must not be None!"
        # assert os.path.exists(video_path), f"Video path must exist, path {video_path} is not found!"

        self.model_id = model_id
        self.video_path = video_path
        self.prompt_path = prompt_path
        self.prompt = None


        if prompt_path is not None:
            assert os.path.exists(
                prompt_path
            ), f"Prompt path must exist, path {prompt_path} is not found!"
            with open(prompt_path, "r") as f:
                self.prompt = f.read().strip()
        self.max_new_tokens = max_new_tokens

        self.template_kwargs = dict(
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            return_tensors=return_tensors,
            return_dict=return_dict,
        )

        # load the processor
        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            trust_remote_code=trust_remote_code,
            dtype=dtype,
            device_map=device_map,
        )

        # load the model
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            trust_remote_code=trust_remote_code,
            dtype=dtype,
            device_map=device_map,
        )


    def forward(self, prompt: str = None, video_path: str = None, image_list: list = None):
        # priority: explicit prompt > prompt loaded from prompt_path > default

        if prompt is None:
            prompt = (
                self.prompt
                if self.prompt is not None
                else ""
            )

        video_path = video_path if video_path is not None else self.video_path

        # build the content: text, then optional images, then optional video.
        # each image can be a file path, URL, or PIL.Image
        content = [dict(type="text", text=prompt)]
        for img in image_list or []:
            content.append(dict(type="image", image=img))
        if video_path is not None:
            content.append(dict(type="video", video=video_path))

        messages = [{"role": "user", "content": content}]

        inputs = self.processor.apply_chat_template(messages, **self.template_kwargs)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        # generate output
        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens
            )

        # only get generated tokens; decode them to text
        generated_tokens = generated_ids[0, inputs["input_ids"].size(1) :]
        return self.processor.tokenizer.decode(
            generated_tokens, skip_special_tokens=True
        )
