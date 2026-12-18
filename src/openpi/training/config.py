"""See _CONFIGS for the list of available configs."""

import abc
import json
import os
from collections.abc import Sequence
import dataclasses
import difflib
import logging
import pathlib
from typing import Any, Protocol, TypeAlias

import etils.epath as epath
import flax.nnx as nnx
from typing_extensions import override
import tyro

import openpi.models.model as _model
import openpi.models.pi0 as pi0
import openpi.models.pi0_fast as pi0_fast
import openpi.models.tokenizer as _tokenizer
import openpi.policies.aloha_policy as aloha_policy
import openpi.policies.droid_policy as droid_policy
import openpi.policies.libero_policy as libero_policy
import openpi.policies.robocasa_policy as robocasa_policy
import openpi.shared.download as _download
import openpi.shared.normalize as _normalize
import openpi.training.droid_rlds_dataset as droid_rlds_dataset
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms
import numpy as np

import openpi.groot_utils.groot_openpi_dataset as _groot_openpi_dataset
from robocasa.macros import DATASET_BASE_PATH
from robocasa.utils.dataset_registry import DATASET_SOUP_REGISTRY

ModelType: TypeAlias = _model.ModelType
# Work around a tyro issue with using nnx.filterlib.Filter directly.
Filter: TypeAlias = nnx.filterlib.Filter


@dataclasses.dataclass(frozen=True)
class AssetsConfig:
    """Determines the location of assets (e.g., norm stats) that will be used to set up the data pipeline.

    These assets will be replicated inside the checkpoint under the `assets/asset_id` directory.

    This can be used to load assets from a different checkpoint (e.g., base model checkpoint) or some other
    centralized location. For example, to load the norm stats for the Trossen robot from the base model checkpoint
    during fine-tuning, use:

    ```
    AssetsConfig(
        assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
        asset_id="trossen",
    )
    ```
    """

    # Assets directory. If not provided, the config assets_dirs will be used. This is useful to load assets from
    # a different checkpoint (e.g., base model checkpoint) or some other centralized location.
    assets_dir: str | None = None

    # Asset id. If not provided, the repo id will be used. This allows users to reference assets that describe
    # different robot platforms.
    asset_id: str | None = None


@dataclasses.dataclass(frozen=True)
class DataConfig:
    # LeRobot repo id. If None, fake data will be created.
    repo_id: str | None = None
    # Directory within the assets directory containing the data assets.
    asset_id: str | None = None
    # Contains precomputed normalization stats. If None, normalization will not be performed.
    norm_stats: dict[str, _transforms.NormStats] | None = None

    # Used to adopt the inputs from a dataset specific format to a common format
    # which is expected by the data transforms.
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Data transforms, typically include robot specific transformations. Will be applied
    # before the data is normalized. See `model.Observation` and `model.Actions` to learn about the
    # normalized data.
    data_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Model specific transforms. Will be applied after the data is normalized.
    model_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantile_norm: bool = False

    # Names of keys that will be used by the data loader to generate the action sequence. The length of the
    # sequence is defined by the `action_horizon` field in the model config. This should be adjusted if your
    # LeRobot dataset is using different keys to represent the action.
    action_sequence_keys: Sequence[str] = ("actions",)

    # If true, will use the LeRobot dataset task to define the prompt.
    prompt_from_task: bool = False

    # Only used for RLDS data loader (ie currently only used for DROID).
    rlds_data_dir: str | None = None
    # Action space for DROID dataset.
    action_space: droid_rlds_dataset.DroidActionSpace | None = None
    
    # Action dimension for padding (used by Groot datasets)
    action_dim: int | None = None
    
    # Multi-dataset support for Groot datasets
    data_dirs: list[str] | None = None  # List of data directories for multi-dataset
    dataset_weights: list[float] | None = None  # Weights for each dataset in multi-dataset

    # SIRIUS-style (https://ut-austin-rpl.github.io/sirius/) intervention/robot resampling
    # target for HITL datasets with an is_intervention column (see LeRobotRobocasaHitlDataConfig).
    # If None (default), no resampling is applied and training uses standard shuffled sampling.
    intervention_p_target: float | None = None


class GroupFactory(Protocol):
    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        """Create a group."""


@dataclasses.dataclass(frozen=True)
class ModelTransformFactory(GroupFactory):
    """Creates model transforms for standard pi0 models."""

    # If provided, will determine the default prompt that be used by the model.
    default_prompt: str | None = None

    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        match model_config.model_type:
            case _model.ModelType.PI0:
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                        ),
                    ],
                )
            case _model.ModelType.PI0_FAST:
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizeFASTInputs(
                            _tokenizer.FASTTokenizer(model_config.max_token_len),
                        ),
                    ],
                    outputs=[
                        _transforms.ExtractFASTActions(
                            _tokenizer.FASTTokenizer(model_config.max_token_len),
                            action_horizon=model_config.action_horizon,
                            action_dim=model_config.action_dim,
                        )
                    ],
                )


@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    # The LeRobot repo id.
    repo_id: str | None = None
    # Determines how the assets will be loaded.
    assets: AssetsConfig = dataclasses.field(default_factory=AssetsConfig)
    # Base config that will be updated by the factory.
    base_config: tyro.conf.Suppress[DataConfig | None] = None

    @abc.abstractmethod
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        """Create a data config."""

    def create_base_config(self, assets_dirs: pathlib.Path) -> DataConfig:
        repo_id = self.repo_id if self.repo_id is not tyro.MISSING else None
        asset_id = self.assets.asset_id or repo_id
        base = self.base_config or DataConfig()
        # Preserve pre-supplied norm_stats; only load if not provided
        existing_stats = base.norm_stats
        loaded_stats = None if existing_stats is not None else self._load_norm_stats(
            epath.Path(self.assets.assets_dir or assets_dirs), asset_id
        )
        return dataclasses.replace(
            base,
            repo_id=repo_id,
            asset_id=asset_id,
            norm_stats=existing_stats if existing_stats is not None else loaded_stats,
        )

    def _load_norm_stats(self, assets_dir: epath.Path, asset_id: str | None) -> dict[str, _transforms.NormStats] | None:
        if asset_id is None:
            return None
        try:
            data_assets_dir = str(assets_dir / asset_id)
            norm_stats = _normalize.load(_download.maybe_download(data_assets_dir))
            logging.info(f"Loaded norm stats from {data_assets_dir}")
            return norm_stats
        except FileNotFoundError:
            # NOTE: this used to fall back to _groot_openpi_dataset._convert_stats_from_repo_meta,
            # which doesn't exist (confirmed -- AttributeError, not just unimplemented) and was
            # already marked "# TODO: fix" here in the base commit before any HITL LoRA work
            # started. Since it could never have succeeded, removing the call is a no-op for any
            # config that actually needs a working fallback; it just stops this from crashing.
            # For non-Groot configs like LeRobotRobocasaHitlDataConfig there is no fallback at
            # all -- run `scripts/compute_norm_stats.py` first, same as before.
            logging.info(f"Norm stats not found in {data_assets_dir}.")
        return None


@dataclasses.dataclass(frozen=True)
class FakeDataConfig(DataConfigFactory):
    repo_id: str = "fake"

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return DataConfig(repo_id=self.repo_id)


@dataclasses.dataclass(frozen=True)
class SimpleDataConfig(DataConfigFactory):
    # Factory for the data transforms.
    data_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=GroupFactory)
    # Factory for the model transforms.
    model_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=ModelTransformFactory)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return dataclasses.replace(
            self.create_base_config(assets_dirs),
            data_transforms=self.data_transforms(model_config),
            model_transforms=self.model_transforms(model_config),
            use_quantile_norm=model_config.model_type == ModelType.PI0_FAST,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotAlohaDataConfig(DataConfigFactory):
    # If true, will convert joint dimensions to deltas with respect to the current state before passing to the model.
    # Gripper dimensions will remain in absolute values.
    use_delta_joint_actions: bool = True
    # If provided, will be injected into the input data if the "prompt" key is not present.
    default_prompt: str | None = None
    # If true, this will convert the joint and gripper values from the standard Aloha space to
    # the space used by the pi internal runtime which was used to train the base model. People who
    # use standard Aloha data should set this to true.
    adapt_to_pi: bool = True

    # Repack transforms.
    repack_transforms: tyro.conf.Suppress[_transforms.Group] = dataclasses.field(
        default=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {"cam_high": "observation.images.top"},
                        "state": "observation.state",
                        "actions": "action",
                    }
                )
            ]
        )
    )
    # Action keys that will be used to read the action sequence from the dataset.
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        data_transforms = _transforms.Group(
            inputs=[aloha_policy.AlohaInputs(action_dim=model_config.action_dim, adapt_to_pi=self.adapt_to_pi)],
            outputs=[aloha_policy.AlohaOutputs(adapt_to_pi=self.adapt_to_pi)],
        )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs),
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotLiberoDataConfig(DataConfigFactory):
    """
    This config is used to configure transforms that are applied at various parts of the data pipeline.
    For your own dataset, you can copy this class and modify the transforms to match your dataset based on the
    comments below.
    """

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        # The repack transform is *only* applied to the data coming from the dataset,
        # and *not* during inference. We can use it to make inputs from the dataset look
        # as close as possible to those coming from the inference environment (e.g. match the keys).
        # Below, we match the keys in the dataset (which we defined in the data conversion script) to
        # the keys we use in our inference pipeline (defined in the inference script for libero).
        # For your own dataset, first figure out what keys your environment passes to the policy server
        # and then modify the mappings below so your dataset's keys get matched to those target keys.
        # The repack transform simply remaps key names here.
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/wrist_image": "wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        # The data transforms are applied to the data coming from the dataset *and* during inference.
        # Below, we define the transforms for data going into the model (``inputs``) and the transforms
        # for data coming out of the model (``outputs``) (the latter is only used during inference).
        # We defined these transforms in `libero_policy.py`. You can check the detailed comments there for
        # how to modify the transforms to match your dataset. Once you created your own transforms, you can
        # replace the transforms below with your own.
        data_transforms = _transforms.Group(
            inputs=[libero_policy.LiberoInputs(action_dim=model_config.action_dim, model_type=model_config.model_type)],
            outputs=[libero_policy.LiberoOutputs()],
        )

        # One additional data transform: pi0 models are trained on delta actions (relative to the first
        # state in each action chunk). IF your data has ``absolute`` actions (e.g. target joint angles)
        # you can uncomment the following line to convert the actions to delta actions. The only exception
        # is for the gripper actions which are always absolute.
        # In the example below, we would apply the delta conversion to the first 6 actions (joints) and
        # leave the 7th action (gripper) unchanged, i.e. absolute.
        # In Libero, the raw actions in the dataset are already delta actions, so we *do not* need to
        # apply a separate delta conversion (that's why it's commented out). Choose whether to apply this
        # transform based on whether your dataset uses ``absolute`` or ``delta`` actions out of the box.

        # TODO(karl): comment this out once we have updated the Libero checkpoints to not use
        # the delta action transform
        delta_action_mask = _transforms.make_bool_mask(6, -1)
        data_transforms = data_transforms.push(
            inputs=[_transforms.DeltaActions(delta_action_mask)],
            outputs=[_transforms.AbsoluteActions(delta_action_mask)],
        )

        # Model transforms include things like tokenizing the prompt and action targets
        # You do not need to change anything here for your own dataset.
        model_transforms = ModelTransformFactory()(model_config)

        # We return all data transforms for training and inference. No need to change anything here.
        return dataclasses.replace(
            self.create_base_config(assets_dirs),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class RLDSDroidDataConfig(DataConfigFactory):
    """
    Config for training on DROID, using RLDS data format (for efficient training on larger datasets).
    """

    rlds_data_dir: str | None = None
    action_space: droid_rlds_dataset.DroidActionSpace | None = None

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "observation/image",
                        "observation/wrist_image_left": "observation/wrist_image",
                        "observation/joint_position": "observation/joint_position",
                        "observation/gripper_position": "observation/gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(action_dim=model_config.action_dim, model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )

        if self.action_space == droid_rlds_dataset.DroidActionSpace.JOINT_POSITION:
            # Data loader returns absolute joint position actions -- convert to delta actions for training.
            delta_action_mask = _transforms.make_bool_mask(7, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory()(model_config)

        assert self.rlds_data_dir is not None, "Need to set rlds data dir for RLDS data loader."

        return dataclasses.replace(
            self.create_base_config(assets_dirs),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            use_quantile_norm=model_config.model_type == ModelType.PI0_FAST,
            rlds_data_dir=self.rlds_data_dir,
            action_space=self.action_space,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotRobocasaDataConfig(DataConfigFactory):
    """Config for training on Groot datasets."""
    
    repo_id: str | None = None
    
    data_dirs: Any | None = None
    dataset_weights: list[float] | None = None
    
    action_dim: int | None = None
    
    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group()

        data_transforms = _transforms.Group(
            inputs=[robocasa_policy.RobocasaInputs(action_dim=model_config.action_dim, model_type=model_config.model_type)],
            outputs=[robocasa_policy.RobocasaOutputs()],
        )

        model_transforms = ModelTransformFactory()(model_config)

        base = self.create_base_config(assets_dirs)

        # Fallback: if norm_stats not found via assets/repo meta, combine from all data_dirs
        fallback_norm_stats = None
        if base.norm_stats is None and self.data_dirs and len(self.data_dirs) > 0:
            if len(self.data_dirs) == 1:
                d = self.data_dirs[0]
                norm_stats = _groot_openpi_dataset._load_norm_stats_from_groot_dataset(d)
                if norm_stats is not None:
                    fallback_norm_stats = norm_stats
                    logging.info(f"Loaded norm stats from local data dir: {d}")
            else:
                norm_stats = _groot_openpi_dataset._load_norm_stats_from_groot_mixture_dataset(self.data_dirs)
                if norm_stats is not None:
                    fallback_norm_stats = norm_stats
                    logging.info(f"Loaded combined norm stats from {len(self.data_dirs)} data dirs")
 
        return dataclasses.replace(
            base,
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_dim=model_config.action_dim,
            data_dirs=self.data_dirs,
            dataset_weights=self.dataset_weights,
            norm_stats=base.norm_stats or fallback_norm_stats,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotRobocasaHitlDataConfig(DataConfigFactory):
    """Plain-LeRobot (not Groot) config for datasets written by
    examples/robocasa/convert_hitl_hdf5_to_lerobot.py, which uses the image/wrist_image/state/
    actions schema from Arpitrf/semantic_corrections's lerobot_export.py rather than
    LeRobotRobocasaDataConfig's Groot format. Mirrors LeRobotLiberoDataConfig's repack pattern;
    no delta-action transform, since RoboCasa's 12-dim action space (EE pos/rot deltas + gripper +
    base motion + control mode) isn't joint angles and LeRobotRobocasaDataConfig doesn't apply one
    either.
    """

    # SIRIUS-style (https://ut-austin-rpl.github.io/sirius/) target fraction of intervention
    # frames per training batch, via a WeightedRandomSampler over the dataset's is_intervention
    # column (see data_loader.create_torch_data_loader). 0.5 is the natural 2-class analog of
    # SIRIUS's own default -- unablated for this dataset, see README_HITL_LORA.md.
    intervention_p_target: float | None = 0.5

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/wrist_image": "wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        data_transforms = _transforms.Group(
            inputs=[robocasa_policy.RobocasaInputs(action_dim=model_config.action_dim, model_type=model_config.model_type)],
            outputs=[robocasa_policy.RobocasaOutputs()],
        )

        model_transforms = ModelTransformFactory()(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            intervention_p_target=self.intervention_p_target,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotDroidHitlDataConfig(DataConfigFactory):
    """Real-DROID-robot sibling of LeRobotRobocasaHitlDataConfig, for datasets written by
    convert_realworld_hitl_hdf5_to_lerobot.py: same image/wrist_image/state/actions schema and
    SIRIUS-style intervention_p_target reweighting, but wired to droid_policy.DroidHitlInputs
    (state is joint_position++gripper_position, action is joint_velocity++gripper_position, both
    8-dim) instead of robocasa_policy's EE-pose state / EE-delta action space. No delta-action
    transform: the action is already joint *velocity*, not absolute position.
    """

    intervention_p_target: float | None = 0.5

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "image",
                        "observation/wrist_image_left": "wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidHitlInputs(action_dim=model_config.action_dim, model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )

        model_transforms = ModelTransformFactory()(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            intervention_p_target=self.intervention_p_target,
        )


@dataclasses.dataclass
class TrainConfig:
    # Name of the config. Must be unique. Will be used to reference this config.
    name: tyro.conf.Suppress[str]
    # Project name.
    project_name: str = "openpi"
    # Experiment name. Will be used to name the metadata and checkpoint directories.
    exp_name: str = tyro.MISSING

    # Defines the model config. Some attributes (action_dim, action_horizon, and max_token_len) are shared by all models
    # -- see BaseModelConfig. Specific model implementations (e.g., Pi0Config) inherit from BaseModelConfig and may
    # define additional attributes.
    model: _model.BaseModelConfig = dataclasses.field(default_factory=pi0.Pi0Config)

    # A weight loader can optionally load (possibly partial) weights from disk after the model is initialized.
    weight_loader: weight_loaders.WeightLoader = dataclasses.field(default_factory=weight_loaders.NoOpWeightLoader)

    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(default_factory=_optimizer.CosineDecaySchedule)
    optimizer: _optimizer.OptimizerConfig = dataclasses.field(default_factory=_optimizer.AdamW)
    ema_decay: float | None = 0.99

    # Specifies which weights should be frozen.
    freeze_filter: tyro.conf.Suppress[Filter] = dataclasses.field(default_factory=nnx.Nothing)

    # Determines the data to be trained on.
    data: DataConfigFactory = dataclasses.field(default_factory=FakeDataConfig)

    # Base directory for config assets (e.g., norm stats).
    assets_base_dir: str = "./assets"
    # Base directory for checkpoints.
    checkpoint_base_dir: str = "./checkpoints"

    # Random seed that will be used by random generators during training.
    seed: int = 42
    # Global batch size.
    batch_size: int = 32
    # Number of workers to use for the data loader. Increasing this number will speed up data loading but
    # will increase memory and CPU usage.
    num_workers: int = 2
    # Number of train steps (batches) to run.
    num_train_steps: int = 30_000

    # How often (in steps) to log training metrics.
    log_interval: int = 100
    # How often (in steps) to save checkpoints.
    save_interval: int = 1000
    # If set, any existing checkpoints matching step % keep_period == 0 will not be deleted.
    keep_period: int | None = 5000

    # If true, will overwrite the checkpoint directory if it already exists.
    overwrite: bool = False
    # If true, will resume training from the last checkpoint.
    resume: bool = False

    # If true, will enable wandb logging.
    wandb_enabled: bool = True

    # Used to pass metadata to the policy server.
    policy_metadata: dict[str, Any] | None = None

    # If the value is greater than 1, FSDP will be enabled and shard across number of specified devices; overall
    # device memory will be reduced but training could potentially be slower.
    # eg. if total device is 4 and fsdp devices is 2; then the model will shard to 2 devices and run
    # data parallel between 2 groups of devices.
    fsdp_devices: int = 1

    @property
    def assets_dirs(self) -> pathlib.Path:
        """Get the assets directory for this config."""
        return (pathlib.Path(self.assets_base_dir) / self.name).resolve()

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        """Get the checkpoint directory for this config."""
        if not self.exp_name:
            raise ValueError("--exp_name must be set")
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        """Get the filter for the trainable parameters."""
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))

    def __post_init__(self) -> None:
        if self.resume and self.overwrite:
            raise ValueError("Cannot resume and overwrite at the same time.")


# Path to the pi0_robocasa_pretrain_human300 checkpoint downloaded by scripts/download_checkpoint.py
# (a pi0_base checkpoint already pretrained on the full RoboCasa pretrain_human300 soup). Used
# below as the LoRA finetuning start point for the CoffeeSetupMug HITL config, instead of generic
# pi0_base, so it only has to learn the task-specific correction from a handful of demos, not
# RoboCasa's action space/cameras/embodiment from scratch too.
_ROBOCASA_PRETRAIN_HUMAN300_PARAMS = os.path.expanduser(
    "~/.cache/openpi/robocasa/robocasa365_checkpoints/pi0/pi0_robocasa_pretrain_human300/"
    "multitask_learning/75000/params"
)

# Released pi0-DROID checkpoint (flow action decoding, joint-velocity-compatible action space via
# droid_policy's 8-dim state/action convention). Used as the LoRA finetuning start point for
# real-world HITL configs below, so training only has to learn the task-specific correction from a
# handful of real-robot demos, not DROID's action space/cameras/embodiment from scratch.
_PI0_DROID_PARAMS = "gs://openpi-assets/checkpoints/pi0_droid/params"

# Use `get_config` if you need to get a config by name in your code.
_CONFIGS = [
    #
    # Inference Aloha configs.
    #
    TrainConfig(
        name="pi0_aloha",
        model=pi0.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_towel",
        model=pi0.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="fold the towel",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_tupperware",
        model=pi0.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="open the tupperware and put the food on the plate",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    #
    # Inference DROID configs.
    #
    TrainConfig(
        name="pi0_droid",
        model=pi0.Pi0Config(action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(action_dim=model.action_dim)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    TrainConfig(
        name="pi0_fast_droid",
        model=pi0_fast.Pi0FASTConfig(action_dim=8, action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(action_dim=model.action_dim, model_type=ModelType.PI0_FAST)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    #
    # Fine-tuning Libero configs.
    #
    # These train configs define the hyperparameters for fine-tuning the base model on your own dataset.
    # They are used to define key elements like the dataset you are training on, the base checkpoint you
    # are using, and other hyperparameters like how many training steps to run or what learning rate to use.
    # For your own dataset, you can copy this class and modify the dataset name, and data transforms based on
    # the comments below.
    TrainConfig(
        # Change the name to reflect your model and dataset.
        name="pi0_libero",
        # Here you define the model config -- In this example we use pi0 as the model
        # architecture and perform *full* finetuning. in the examples below we show how to modify
        # this to perform *low-memory* (LORA) finetuning and use pi0-FAST as an alternative architecture.
        model=pi0.Pi0Config(),
        # Here you define the dataset you are training on. In this example we use the Libero
        # dataset. For your own dataset, you can change the repo_id to point to your dataset.
        # Also modify the DataConfig to use the new config you made for your dataset above.
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(
                # This flag determines whether we load the prompt (i.e. the task instruction) from the
                # ``task`` field in the LeRobot dataset. If set to True, the prompt will show up in
                # a field called ``prompt`` in the input dict. The recommended setting is True.
                prompt_from_task=True,
            ),
        ),
        # Here you define which pre-trained checkpoint you want to load to initialize the model.
        # This should match the model config you chose above -- i.e. in this case we use the pi0 base model.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        # Below you can define other hyperparameters like the learning rate, number of training steps, etc.
        # Check the base TrainConfig class for a full list of available hyperparameters.
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_libero_low_mem_finetune",
        # Here is an example of loading a pi0 model for LoRA fine-tuning.
        model=pi0.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=30_000,
        # The freeze filter defines which parameters should be frozen during training.
        # We have a convenience function in the model config that returns the default freeze filter
        # for the given model config for LoRA finetuning. Just make sure it matches the model config
        # you chose above.
        freeze_filter=pi0.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi0_fast_libero",
        # Here is an example of loading a pi0-FAST model for full finetuning.
        # Modify action_dim and action_horizon to match your dataset (action horizon is equal to
        # the desired action chunk length).
        # The max_token_len is the maximum number of (non-image) tokens the model can handle.
        # This includes the tokenized prompt, proprioceptive state, and (FAST-tokenized) action tokens.
        # Choosing this value too small may chop off tokens at the end of your sequence (the code will throw
        # a warning), while choosing it too large will waste memory (since we pad each batch element to the
        # max_token_len). A good rule of thumb is to use approx 180 for single-arm robots, and approx 250 for
        # two-arm robots. Generally, err on the lower side here first, and potentially increase the value if
        # you see many warnings being thrown during training.
        model=pi0_fast.Pi0FASTConfig(action_dim=7, action_horizon=10, max_token_len=180),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
        ),
        # Note that we load the pi0-FAST base model checkpoint here.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_fast_libero_low_mem_finetune",
        # Here is an example of loading a pi0-FAST model for LoRA finetuning.
        # For setting action_dim, action_horizon, and max_token_len, see the comments above.
        model=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        num_train_steps=30_000,
        # Again, make sure to match the model config above when extracting the freeze filter
        # that specifies which parameters should be frozen during LoRA finetuning.
        freeze_filter=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    #
    # Fine-tuning Aloha configs.
    #
    # This is a test config that is used to illustate how train on a custom LeRobot dataset.
    # For instuctions on how to convert and train on your own Aloha dataset see examples/aloha_real/README.md
    TrainConfig(
        name="pi0_aloha_pen_uncap",
        model=pi0.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    #
    # Fine-tuning DROID configs.
    #
    TrainConfig(
        name="pi0_fast_droid_finetune",
        model=pi0_fast.Pi0FASTConfig(
            action_dim=8,
            action_horizon=16,
            max_token_len=180,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid",
            # Set this to the path to your DROID RLDS dataset (the parent directory of the `droid` directory).
            rlds_data_dir="<path_to_droid_rlds_dataset>",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        num_train_steps=100_000,  # 100k steps should be sufficient, takes ~2 days on 8x H100s
        batch_size=256,
        log_interval=100,
        save_interval=5000,
        keep_period=20_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    #
    # ALOHA Sim configs. This config is used to demonstrate how to train on a simple simulated environment.
    #
    TrainConfig(
        name="pi0_aloha_sim",
        model=pi0.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="lerobot/aloha_sim_transfer_cube_human",
            default_prompt="Transfer cube",
            use_delta_joint_actions=False,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    #
    # Debugging configs.
    #
    TrainConfig(
        name="debug",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        save_interval=100,
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="debug_restore",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        weight_loader=weight_loaders.CheckpointWeightLoader("./checkpoints/debug/debug/9/params"),
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
    #
    # RoboCasa dataset configs.
    #
    TrainConfig(
        name="pi0_robocasa_target50",
        model=pi0.Pi0Config(
            max_token_len=96,
        ),
        data=LeRobotRobocasaDataConfig(
            data_dirs=DATASET_SOUP_REGISTRY["target50"],
        ),
	    weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=500000,
        save_interval=5000,
        keep_period=10000,
        batch_size=64,
        num_workers=4,
    ),
    TrainConfig(
        name="pi0_robocasa_finetune_target_atomic_seen",
        model=pi0.Pi0Config(
            max_token_len=96,
        ),
        data=LeRobotRobocasaDataConfig(
            data_dirs=DATASET_SOUP_REGISTRY["target_atomic_seen"],
        ),
	    weight_loader=weight_loaders.CheckpointWeightLoader("INSERT_CKPTPOINT_HERE"),
        num_train_steps=100000,
        save_interval=5000,
        keep_period=5000,
        batch_size=64,
        num_workers=4,
    ),
    TrainConfig(
        name="pi0_robocasa_finetune_target_composite_seen",
        model=pi0.Pi0Config(
            max_token_len=96,
        ),
        data=LeRobotRobocasaDataConfig(
            data_dirs=DATASET_SOUP_REGISTRY["target_composite_seen"],
        ),
	    weight_loader=weight_loaders.CheckpointWeightLoader("INSERT_CKPTPOINT_HERE"),
        num_train_steps=100000,
        save_interval=5000,
        keep_period=5000,
        batch_size=64,
        num_workers=4,
    ),
    TrainConfig(
        name="pi0_robocasa_finetune_target_composite_unseen",
        model=pi0.Pi0Config(
            max_token_len=96,
        ),
        data=LeRobotRobocasaDataConfig(
            data_dirs=DATASET_SOUP_REGISTRY["target_composite_unseen"],
        ),
	    weight_loader=weight_loaders.CheckpointWeightLoader("INSERT_CKPTPOINT_HERE"),
        num_train_steps=100000,
        save_interval=5000,
        keep_period=5000,
        batch_size=64,
        num_workers=4,
    ),
    TrainConfig(
        name="pi0_robocasa_target_atomic_seen",
        model=pi0.Pi0Config(
            max_token_len=96,
        ),
        data=LeRobotRobocasaDataConfig(
            data_dirs=DATASET_SOUP_REGISTRY["target_atomic_seen"],
        ),
	    weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=100000,
        save_interval=5000,
        keep_period=10000,
        batch_size=64,
        num_workers=4,
    ),
    TrainConfig(
        name="pi0_robocasa_target_atomic_seen_random_weight_init",
        model=pi0.Pi0Config(
            max_token_len=96,
        ),
        data=LeRobotRobocasaDataConfig(
            data_dirs=DATASET_SOUP_REGISTRY["target_atomic_seen"],
        ),
	    weight_loader=weight_loaders.NoOpWeightLoader(),
        num_train_steps=100000,
        save_interval=5000,
        keep_period=10000,
        batch_size=64,
        num_workers=4,
    ),
    TrainConfig(
        name="pi0_robocasa_target_atomic_seen_paligemma_init",
        model=pi0.Pi0Config(
            max_token_len=96,
        ),
        data=LeRobotRobocasaDataConfig(
            data_dirs=DATASET_SOUP_REGISTRY["target_atomic_seen"],
        ),
	    weight_loader=weight_loaders.PaliGemmaWeightLoader(),
        num_train_steps=100000,
        save_interval=5000,
        keep_period=10000,
        batch_size=64,
        num_workers=4,
    ),
    TrainConfig(
        name="pi0_robocasa_target_composite_seen",
        model=pi0.Pi0Config(
            max_token_len=96,
        ),
        data=LeRobotRobocasaDataConfig(
            data_dirs=DATASET_SOUP_REGISTRY["target_composite_seen"],
        ),
	    weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=100000,
        save_interval=5000,
        keep_period=10000,
        batch_size=64,
        num_workers=4,
    ),
    TrainConfig(
        name="pi0_robocasa_target_composite_unseen",
        model=pi0.Pi0Config(
            max_token_len=96,
        ),
        data=LeRobotRobocasaDataConfig(
            data_dirs=DATASET_SOUP_REGISTRY["target_composite_unseen"],
        ),
	    weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=100000,
        save_interval=5000,
        keep_period=10000,
        batch_size=64,
        num_workers=4,
    ),
    TrainConfig(
        name="pi0_robocasa_pretrain_human300_mg60",
        model=pi0.Pi0Config(
            max_token_len=96,
        ),
        data=LeRobotRobocasaDataConfig(
            data_dirs=DATASET_SOUP_REGISTRY["pretrain_human300_mg60"],
        ),
	    weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=2.5e-5,
            decay_steps=100000,
            decay_lr=2.5e-6,
        ),
        num_train_steps=100000,
        save_interval=5000,
        keep_period=10000,
        batch_size=64,
        num_workers=4,
    ),
    TrainConfig(
        name="pi0_robocasa_pretrain_human300",
        model=pi0.Pi0Config(
            max_token_len=96,
        ),
        data=LeRobotRobocasaDataConfig(
            data_dirs=DATASET_SOUP_REGISTRY["pretrain_human300"],
        ),
	    weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=2.5e-5,
            decay_steps=100000,
            decay_lr=2.5e-6,
        ),
        num_train_steps=100000,
        save_interval=5000,
        keep_period=10000,
        batch_size=64,
        num_workers=4,
    ),
    TrainConfig(
        # LoRA finetune of pi0_robocasa_pretrain_human300 on 5 pooled HITL CoffeeSetupMug demos.
        # See README_HITL_LORA.md for the conversion command and norm-stats step. "steered" frames
        # are dropped entirely and is_intervention is human-only (see convert_hitl_hdf5_to_lerobot.py
        # --include_steered) -- for the A/B sibling that keeps them, see
        # pi0_robocasa_coffeesetupmug_hitl_lora_steered below.
        name="pi0_robocasa_coffeesetupmug_hitl_lora",
        model=pi0.Pi0Config(
            max_token_len=96,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotRobocasaHitlDataConfig(
            repo_id="hitl_coffeesetupmug_all5",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_ROBOCASA_PRETRAIN_HUMAN300_PARAMS),
        freeze_filter=pi0.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
        # The default CosineDecaySchedule warms up for 1_000 steps and decays over 30_000 -- at
        # 20_000 steps that would spend most of the run warming up and never finish decaying (LR
        # would end near peak). Rescaled to the actual run length, keeping the same
        # warmup:decay ratio as skand/coffeesetupmug-dagger-rounds's hgdagger_lora_configs (which
        # was itself tuned for a 5_000-step run: warmup_steps=200, decay_steps=5_000) scaled 4x for
        # this 20_000-step run.
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=800,
            peak_lr=2.5e-5,
            decay_steps=20_000,
            decay_lr=2.5e-6,
        ),
        num_train_steps=20_000,
        # checkpoints.py hardcodes max_to_keep=1 (shared across every TrainConfig), which deletes
        # all but the most recent checkpoint unless a step's number is divisible by keep_period --
        # setting keep_period == save_interval keeps every checkpoint written, with no wasted
        # write-then-immediately-rotated-away churn. At 20_000 steps, save_interval=500 (matching
        # the 5_000-step run's cadence) would write all 40 checkpoints (~280GiB for this run alone,
        # ~560GiB for both A/B variants combined) against only ~330GiB free on /mnt/hdd1.
        # save_interval=2500 instead writes 8 checkpoints (2500, 5000, ..., 17500, plus the final
        # step 19999, which is always saved and kept regardless) -- same cadence as the original
        # sirius_lora_v1 run, ~56GiB for this run / ~112GiB for both variants.
        save_interval=2_500,
        keep_period=2_500,
        batch_size=8,
        num_workers=2,
        # wandb.init()'s entity isn't a TrainConfig field (train.py doesn't pass one) -- set
        # WANDB_ENTITY=robin-lab in the environment when launching to log there.
        project_name="semantic-corrections",
        assets_base_dir="/mnt/hdd1/sa53925/openpi-robocasa/assets",
        checkpoint_base_dir="/mnt/hdd1/sa53925/openpi-robocasa/checkpoints",
    ),
    TrainConfig(
        # A/B sibling of pi0_robocasa_coffeesetupmug_hitl_lora: identical in every respect except
        # the dataset -- built with convert_hitl_hdf5_to_lerobot.py --include_steered, so "steered"
        # frames are kept and counted as is_intervention alongside "human" instead of being
        # dropped entirely. Requested by Arpit to see whether dropping steered frames actually
        # mattered, holding everything else (LR schedule, step count, preintv_window=10) fixed.
        name="pi0_robocasa_coffeesetupmug_hitl_lora_steered",
        model=pi0.Pi0Config(
            max_token_len=96,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotRobocasaHitlDataConfig(
            repo_id="hitl_coffeesetupmug_all5_steered",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_ROBOCASA_PRETRAIN_HUMAN300_PARAMS),
        freeze_filter=pi0.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=800,
            peak_lr=2.5e-5,
            decay_steps=20_000,
            decay_lr=2.5e-6,
        ),
        num_train_steps=20_000,
        save_interval=2_500,  # see pi0_robocasa_coffeesetupmug_hitl_lora's comment -- disk budget
        keep_period=2_500,
        batch_size=8,
        num_workers=2,
        project_name="semantic-corrections",
        assets_base_dir="/mnt/hdd1/sa53925/openpi-robocasa/assets",
        checkpoint_base_dir="/mnt/hdd1/sa53925/openpi-robocasa/checkpoints",
    ),
    TrainConfig(
        # No-corrections ablation sibling of pi0_robocasa_coffeesetupmug_hitl_lora(_steered):
        # same 5 demos, but built with convert_hitl_hdf5_to_lerobot.py --robot_only, which drops
        # every "human"/"steered" frame outright and keeps only the autonomous-policy rollout.
        # is_intervention is all-zero in this dataset, so intervention_p_target is None here
        # (data_loader._intervention_sampler requires both classes present and raises otherwise)
        # -- plain shuffling instead of the 50/50 SIRIUS resampling used by the other two configs.
        # Everything else (LR schedule, step count) is held fixed so a training run on this
        # isolates how much the human/steered correction frames are contributing, vs. just having
        # more autonomous rollout to imitate.
        name="pi0_robocasa_coffeesetupmug_hitl_lora_robotonly",
        model=pi0.Pi0Config(
            max_token_len=96,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotRobocasaHitlDataConfig(
            repo_id="hitl_coffeesetupmug_all5_robotonly",
            base_config=DataConfig(prompt_from_task=True),
            intervention_p_target=None,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_ROBOCASA_PRETRAIN_HUMAN300_PARAMS),
        freeze_filter=pi0.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=800,
            peak_lr=2.5e-5,
            decay_steps=20_000,
            decay_lr=2.5e-6,
        ),
        num_train_steps=20_000,
        save_interval=2_500,  # see pi0_robocasa_coffeesetupmug_hitl_lora's comment -- disk budget
        keep_period=2_500,
        batch_size=8,
        num_workers=2,
        project_name="semantic-corrections",
        assets_base_dir="/mnt/hdd1/sa53925/openpi-robocasa/assets",
        checkpoint_base_dir="/mnt/hdd1/sa53925/openpi-robocasa/checkpoints",
    ),
    TrainConfig(
        # OLAF (https://ut-austin-rpl.github.io/olaf/, arXiv:2310.17555) arm of the CoffeeSetupMug
        # comparison: same 5 demos and the identical LR schedule / step count as
        # pi0_robocasa_coffeesetupmug_hitl_lora, with exactly one difference -- the 50
        # pre-intervention frames that config drops are kept here, their actions replaced by the
        # candidate a VLM picked (from 50 pi0 samples) as best carrying out the human's recorded
        # verbal correction, and labeled is_intervention. Built with
        # convert_hitl_hdf5_to_lerobot.py --olaf_sidecar (see examples/robocasa/olaf_relabel.py).
        # 1735 frames / 540 is_intervention, vs. 1685 / 490 for the no-OLAF sibling.
        #
        # intervention_p_target stays at the 0.5 default -- both classes are present, and the 50
        # relabeled frames therefore carry ~4.6% of the training signal (50/540 of the intervention
        # class, which gets half of every batch), not the 2.9% their raw count suggests.
        #
        # Unexplored alternative, noted rather than built: label the relabeled frames
        # is_intervention=0 instead, i.e. treat them as a SIRIUS "preintv" class at lower weight.
        name="pi0_robocasa_coffeesetupmug_olaf_lora",
        model=pi0.Pi0Config(
            max_token_len=96,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotRobocasaHitlDataConfig(
            repo_id="hitl_coffeesetupmug_all5_olaf",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_ROBOCASA_PRETRAIN_HUMAN300_PARAMS),
        freeze_filter=pi0.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=800,
            peak_lr=2.5e-5,
            decay_steps=20_000,
            decay_lr=2.5e-6,
        ),
        num_train_steps=20_000,
        # Same cadence as the three sibling configs, deliberately: their best eval results came
        # from step 7500, so dropping to save_interval=5_000 would leave nothing to compare there.
        save_interval=2_500,
        keep_period=2_500,
        batch_size=8,
        num_workers=2,
        project_name="semantic-corrections",
        assets_base_dir="/mnt/hdd1/sa53925/openpi-robocasa/assets",
        # Checkpoints go to hdd4, not hdd1 like the sibling configs: this run needs ~72GiB and
        # hdd1 has only 47GiB free (the five existing 20k runs fill it). The siblings deliberately
        # keep their hdd1 paths so their already-written checkpoints stay findable by
        # eval_hgdagger_checkpoints.py -- do not "tidy" them to match this one.
        checkpoint_base_dir="/mnt/hdd4/sa53925/openpi-robocasa/checkpoints",
    ),
    TrainConfig(
        # LoRA finetune of pi0_robocasa_pretrain_human300 on the 10-demo dagger-round-1 HITL data
        # from /mnt/hdd3/arpit/semantic_corrections/expdata/limit_exp/CoffeeSetupMug/ ("limit_exp":
        # training on a single fixed pose (the pi0_hitl_all5/_steered/_robotonly/_olaf configs
        # above) doesn't translate to varied layouts, so this dagger round was collected across
        # varied initial layouts instead). Same recipe as pi0_robocasa_coffeesetupmug_hitl_lora_steered
        # (preintv_window=10, --include_steered) -- these hdf5s only ever label "human"/"robot"
        # (no "steered" frames present), so --include_steered was a no-op at conversion time, kept
        # for recipe consistency with the other CoffeeSetupMug arms. Built with:
        #   python examples/robocasa/convert_hitl_hdf5_to_lerobot.py \
        #       --repo_name hitl_coffeesetupmug_limitexp_dagger1_all10 --include_steered \
        #       --raw_dataset_path <dagger-round-1/demo_0..demo_9.hdf5> \
        #       --demo_name demo_0 demo_1 demo_2 demo_0 demo_4 demo_5 demo_6 demo_7 demo_8 demo_9
        # (demo_3.hdf5's internal group is "demo_0", not "demo_3" -- a quirk of the source data,
        # verified directly against each file rather than assumed).
        name="pi0_robocasa_coffeesetupmug_limitexp_dagger1_hitl_lora",
        model=pi0.Pi0Config(
            max_token_len=96,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotRobocasaHitlDataConfig(
            repo_id="hitl_coffeesetupmug_limitexp_dagger1_all10",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_ROBOCASA_PRETRAIN_HUMAN300_PARAMS),
        freeze_filter=pi0.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=800,
            peak_lr=2.5e-5,
            decay_steps=20_000,
            decay_lr=2.5e-6,
        ),
        num_train_steps=20_000,
        save_interval=2_500,  # see pi0_robocasa_coffeesetupmug_hitl_lora's comment -- disk budget
        keep_period=2_500,
        batch_size=8,
        num_workers=2,
        project_name="semantic-corrections",
        assets_base_dir="/home/arpit/test_projects/semantic_corrections/openpi/assets",
        # hdd1 has only 47GiB free (the existing 20k runs fill it) and this run needs ~56GiB --
        # same reasoning as pi0_robocasa_coffeesetupmug_olaf_lora's hdd4 placement above.
        checkpoint_base_dir="/home/arpit/test_projects/semantic_corrections/openpi/checkpoints",
    ),
    TrainConfig(
        # LoRA finetune of pi0_robocasa_pretrain_human300 on the pooled dagger-round-1 + -round-2
        # HITL data (20 demos total), trained on robin_cluster at
        # /mnt/hdd1/sa53925/openpi-robocasa/checkpoints/pi0_robocasa_coffeesetupmug_limitexp_dagger2_hitl_lora/dagger2_20260915_131136.
        # Same recipe as pi0_robocasa_coffeesetupmug_limitexp_dagger1_hitl_lora above. This entry
        # exists only so serve_policy.py can resolve norm stats locally: the checkpoint's baked-in
        # assets dir is named "hitl_coffeesetupmug_limitexp_dagger1and2_all20" (the repo_id used at
        # train time on the cluster), and asset_id defaults to repo_id, so repo_id must match here
        # or norm-stats loading fails -- the dagger1 config's repo_id ("..._dagger1_all10") won't
        # resolve against this checkpoint's assets.
        name="pi0_robocasa_coffeesetupmug_limitexp_dagger2_hitl_lora",
        model=pi0.Pi0Config(
            max_token_len=96,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotRobocasaHitlDataConfig(
            repo_id="hitl_coffeesetupmug_limitexp_dagger1and2_all20",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_ROBOCASA_PRETRAIN_HUMAN300_PARAMS),
        freeze_filter=pi0.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=800,
            peak_lr=2.5e-5,
            decay_steps=20_000,
            decay_lr=2.5e-6,
        ),
        num_train_steps=20_000,
        save_interval=2_500,
        keep_period=2_500,
        batch_size=8,
        num_workers=2,
        project_name="semantic-corrections",
        assets_base_dir="/home/arpit/test_projects/semantic_corrections/openpi/assets",
        checkpoint_base_dir="/home/arpit/test_projects/semantic_corrections/openpi/checkpoints",
    ),
    TrainConfig(
        # Round 2: same recipe as pi0_robocasa_coffeesetupmug_limitexp_dagger1_hitl_lora above, but
        # pooling dagger-round-1's 10 demos with a newly-collected dagger-round-2 (10 more demos,
        # same varied-layout limit_exp collection). Round 2 hdf5s' internal demo group matches
        # their filename in every case (no demo_3-style quirk this time -- verified directly).
        # Built with:
        #   python examples/robocasa/convert_hitl_hdf5_to_lerobot.py \
        #       --repo_name hitl_coffeesetupmug_limitexp_dagger1and2_all20 --include_steered \
        #       --raw_dataset_path <dagger-round-1/demo_0..9.hdf5> <dagger-round-2/demo_0..9.hdf5> \
        #       --demo_name demo_0 demo_1 demo_2 demo_0 demo_4 demo_5 demo_6 demo_7 demo_8 demo_9 \
        #                   demo_0 demo_1 demo_2 demo_3 demo_4 demo_5 demo_6 demo_7 demo_8 demo_9
        name="pi0_robocasa_coffeesetupmug_limitexp_dagger2_hitl_lora",
        model=pi0.Pi0Config(
            max_token_len=96,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotRobocasaHitlDataConfig(
            repo_id="hitl_coffeesetupmug_limitexp_dagger1and2_all20",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_ROBOCASA_PRETRAIN_HUMAN300_PARAMS),
        freeze_filter=pi0.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=800,
            peak_lr=2.5e-5,
            decay_steps=20_000,
            decay_lr=2.5e-6,
        ),
        num_train_steps=20_000,
        # save_interval=keep_period=5_000 (not the sibling configs' 2_500): each checkpoint is
        # ~8.9GiB (measured from the round-1 run), and every one of hdd1/hdd3/hdd4 is down to
        # 30-47GiB free right now with several other runs writing concurrently -- 8 checkpoints at
        # 2_500 would be ~71GiB, more than any single drive has free. 4 checkpoints (5000, 10000,
        # 15000, plus the always-kept final 19999) is ~36GiB, placed on hdd1 (currently the most
        # free at 47GiB, and not itself a checkpoint target for any other running job right now).
        save_interval=5_000,
        keep_period=5_000,
        batch_size=8,
        num_workers=2,
        project_name="semantic-corrections",
        assets_base_dir="/mnt/hdd1/sa53925/openpi-robocasa/assets",
        checkpoint_base_dir="/mnt/hdd1/sa53925/openpi-robocasa/checkpoints",
    ),
    TrainConfig(
        # LoRA finetune of pi0_robocasa_pretrain_human300 on 7 pooled HITL StartElectricKettle
        # demos. Steered frames dropped entirely, is_intervention = human-only -- the A/B sibling
        # of pi0_robocasa_startelectrickettle_hitl_lora_steered below (steered frames kept), same
        # relationship as pi0_robocasa_coffeesetupmug_hitl_lora vs. its _steered sibling.
        name="pi0_robocasa_startelectrickettle_hitl_lora",
        model=pi0.Pi0Config(
            max_token_len=96,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotRobocasaHitlDataConfig(
            repo_id="hitl_startelectrickettle_all7",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_ROBOCASA_PRETRAIN_HUMAN300_PARAMS),
        freeze_filter=pi0.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=800,
            peak_lr=2.5e-5,
            decay_steps=20_000,
            decay_lr=2.5e-6,
        ),
        num_train_steps=20_000,
        save_interval=2_500,
        keep_period=2_500,
        batch_size=8,
        num_workers=2,
        project_name="semantic-corrections",
        assets_base_dir="/mnt/hdd1/sa53925/openpi-robocasa/assets",
        checkpoint_base_dir="/mnt/hdd1/sa53925/openpi-robocasa/checkpoints",
    ),
    TrainConfig(
        # OLAF arm of the StartElectricKettle comparison. Same 7 demos and the identical LR
        # schedule / step count as pi0_robocasa_startelectrickettle_hitl_lora -- the only
        # difference is that the 70 pre-intervention frames that config drops are kept here with
        # actions a VLM chose (from 50 pi0 chunks) as best carrying out the human's recorded verbal
        # correction, and labeled is_intervention. See examples/robocasa/olaf_relabel.py.
        # 3392 frames / 724 is_intervention, vs 3322 / 654 for the no-OLAF sibling.
        #
        # Checkpoints go to hdd4, not hdd1 like the sibling configs: hdd1 has ~47GiB free and this
        # run needs ~72GiB. The siblings keep their hdd1 paths so their already-written checkpoints
        # stay findable by eval_hgdagger_checkpoints.py -- do not "tidy" them to match.
        name="pi0_robocasa_startelectrickettle_olaf_lora",
        model=pi0.Pi0Config(
            max_token_len=96,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotRobocasaHitlDataConfig(
            repo_id="hitl_startelectrickettle_all7_olaf",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_ROBOCASA_PRETRAIN_HUMAN300_PARAMS),
        freeze_filter=pi0.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=800,
            peak_lr=2.5e-5,
            decay_steps=20_000,
            decay_lr=2.5e-6,
        ),
        num_train_steps=20_000,
        save_interval=2_500,
        keep_period=2_500,
        batch_size=8,
        num_workers=2,
        project_name="semantic-corrections",
        assets_base_dir="/mnt/hdd1/sa53925/openpi-robocasa/assets",
        checkpoint_base_dir="/mnt/hdd4/sa53925/openpi-robocasa/checkpoints",
    ),
    TrainConfig(
        # A/B sibling of pi0_robocasa_startelectrickettle_hitl_lora: steered frames kept and
        # counted as is_intervention alongside human, instead of being dropped entirely.
        name="pi0_robocasa_startelectrickettle_hitl_lora_steered",
        model=pi0.Pi0Config(
            max_token_len=96,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotRobocasaHitlDataConfig(
            repo_id="hitl_startelectrickettle_all7_steered",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_ROBOCASA_PRETRAIN_HUMAN300_PARAMS),
        freeze_filter=pi0.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=800,
            peak_lr=2.5e-5,
            decay_steps=20_000,
            decay_lr=2.5e-6,
        ),
        num_train_steps=20_000,
        save_interval=2_500,
        keep_period=2_500,
        batch_size=8,
        num_workers=2,
        project_name="semantic-corrections",
        assets_base_dir="/mnt/hdd1/sa53925/openpi-robocasa/assets",
        checkpoint_base_dir="/mnt/hdd1/sa53925/openpi-robocasa/checkpoints",
    ),
    TrainConfig(
        # LoRA finetune of pi0_robocasa_pretrain_human300 on 4 pooled HITL CloseBlenderLid demos
        # (/mnt/hdd3/sa53925/semantic_corrections/expdata/pi0_hitl/CloseBlenderLid/monitored/ --
        # copied here from Sriniket's uploaded CloseBlenderLid.zip, 2026-09-15; not under Arpit's
        # expdata/ tree since that's not group-writable for this account). Same recipe as the
        # CoffeeSetupMug/StartElectricKettle "_steered" siblings: preintv_window=10 (default),
        # --include_steered. Unlike limitexp_dagger1, --include_steered is NOT a no-op here -- 2 of
        # the 4 demos (2026-09-15-00-41-35, 2026-09-15-01-27-43) do carry "steered" frames (50 and
        # 75 respectively) alongside "human"/"robot"; the other 2 are human/robot only. Built with:
        #   python examples/robocasa/convert_hitl_hdf5_to_lerobot.py \
        #       --repo_name hitl_closeblenderlid_all4 --include_steered \
        #       --raw_dataset_path <4 monitored/<date>/demo_0.hdf5 paths> \
        #       --demo_name demo_0 demo_0 demo_0 demo_0
        # 2423 raw frames -> 2333 after preintv trimming (590/790/472/481 per episode).
        name="pi0_robocasa_closeblenderlid_hitl_lora",
        model=pi0.Pi0Config(
            max_token_len=96,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotRobocasaHitlDataConfig(
            repo_id="hitl_closeblenderlid_all4",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_ROBOCASA_PRETRAIN_HUMAN300_PARAMS),
        freeze_filter=pi0.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=800,
            peak_lr=2.5e-5,
            decay_steps=20_000,
            decay_lr=2.5e-6,
        ),
        num_train_steps=20_000,
        save_interval=2_500,  # see pi0_robocasa_coffeesetupmug_hitl_lora's comment -- disk budget
        keep_period=2_500,
        batch_size=8,
        num_workers=2,
        project_name="semantic-corrections",
        # hdd1 (47G free) and hdd4 (83G free, already hosting the active limitexp_dagger1 run) are
        # both tight -- hdd3 has the most headroom (197G free) and already holds the DROID configs'
        # checkpoints under this account (pi0_droid_loadcoffee_hitl_lora et al.), so mirroring that
        # placement here rather than fighting the other two disks for space.
        assets_base_dir="/mnt/hdd3/sa53925/openpi-robocasa/assets",
        checkpoint_base_dir="/mnt/hdd3/sa53925/openpi-robocasa/checkpoints",
    ),
    TrainConfig(
        # OLAF arm of the CloseBlenderLid comparison, sibling of pi0_robocasa_closeblenderlid_hitl_lora
        # above (identical in every field except repo_id/checkpoint dir). Only 3 of the 4 demos were
        # relabeled: 2026-09-15-00-41-35 has no demo_0_assets/keypoints.json (only an ambiguous
        # demo_0_transfer_assets/type_1+type_2/keypoints_transferred.json whose own metadata points
        # test_hdf5/test_frame at a *different* demo -- not trusted enough to repurpose, so its
        # pre-intervention window is dropped the normal SIRIUS way instead of relabeled, same as
        # olaf_relabel.py has no per-path skip and would otherwise crash on the missing file). Built
        # with (window default 10 matches convert's --preintv_window default):
        #   python examples/robocasa/olaf_relabel.py --out_dir olaf_sidecars_closeblenderlid \
        #       --raw_dataset_path <2026-09-14-23-54-43, 2026-09-15-00-28-04, 2026-09-15-01-27-43
        #       demo_0.hdf5 paths> --demo_name demo_0 demo_0 demo_0
        #   python examples/robocasa/convert_hitl_hdf5_to_lerobot.py \
        #       --repo_name hitl_closeblenderlid_all4_olaf --include_steered \
        #       --raw_dataset_path <all 4 demo_0.hdf5 paths> --demo_name demo_0 demo_0 demo_0 demo_0 \
        #       --olaf_sidecar <sidecar for 23-54-43> <sidecar for 00-28-04> none <sidecar for 01-27-43>
        # 2363 frames (2333 in the non-OLAF sibling + the 30 relabeled frames from 3 windows).
        #
        # olaf_report.py --goal lid_knob,blender_lid,blender_top,blender_jar_top,jar_rim (keypoint
        # ids aren't consistent across demos, hence the long preference list): only 1 of 3 windows
        # moved toward its goal keypoint (the CoffeeSetupMug-style grasp correction, rank 0/50); the
        # other 2 (both "position the lid above the blender jar" corrections) moved *away*, rank
        # 49/50, despite better-ranked candidates existing in the pool (oracle -1.43/-0.45 cm) --
        # unlike a "dead window" (no candidate improves at all), the VLM had a closer option and
        # didn't take it. Plausibly a metric-mismatch case like the two noted in the original
        # CoffeeSetupMug/StartElectricKettle report (a correction whose semantic intent is "move
        # away/up first" reads as "away from the goal keypoint" on raw distance) rather than a bad
        # pick, but unverified -- worth an eval comparison against the non-OLAF sibling rather than
        # assuming either way.
        name="pi0_robocasa_closeblenderlid_olaf_lora",
        model=pi0.Pi0Config(
            max_token_len=96,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotRobocasaHitlDataConfig(
            repo_id="hitl_closeblenderlid_all4_olaf",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_ROBOCASA_PRETRAIN_HUMAN300_PARAMS),
        freeze_filter=pi0.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=800,
            peak_lr=2.5e-5,
            decay_steps=20_000,
            decay_lr=2.5e-6,
        ),
        num_train_steps=20_000,
        save_interval=2_500,  # see pi0_robocasa_coffeesetupmug_hitl_lora's comment -- disk budget
        keep_period=2_500,
        batch_size=8,
        num_workers=2,
        project_name="semantic-corrections",
        # Same hdd3 placement as the non-OLAF sibling -- 197G free comfortably covers both ~56GiB
        # runs, unlike hdd1 (47G free) / hdd4 (83G free, already hosting other active runs).
        assets_base_dir="/mnt/hdd3/sa53925/openpi-robocasa/assets",
        checkpoint_base_dir="/mnt/hdd3/sa53925/openpi-robocasa/checkpoints",
    ),
    #
    # Real-world (non-RoboCasa-sim) HITL LoRA configs. Same DAgger recipe as the RoboCasa configs
    # above (SIRIUS intervention reweighting, preintv_window=10, LoRA), but starting from the
    # released pi0_droid checkpoint instead of pi0_robocasa_pretrain_human300, and reading hdf5s
    # recorded on a real Panda/DROID rig (joint-velocity action space) via
    # convert_realworld_hitl_hdf5_to_lerobot.py rather than convert_hitl_hdf5_to_lerobot.py. These
    # hdf5s' acting_agent is only ever "human"/"robot" (verified on LoadCoffee, 2026-09-14) -- no
    # "steered" label -- so intervention_p_target=0.5 alone gives the target 50/50 robot/human
    # batch mix; there is no steered-inclusion variant to build here unlike the RoboCasa configs.
    #
    TrainConfig(
        # LoRA finetune of the released pi0_droid checkpoint on 4 pooled real-world LoadCoffee HITL
        # demos. action_horizon=10 mirrors pi0_droid's own inference config (src/openpi/training/
        # config.py's "pi0_droid" entry) -- must match since we're starting from its weights.
        # See README_HITL_LORA.md's real-world section for the conversion command and norm-stats
        # step.
        name="pi0_droid_loadcoffee_hitl_lora",
        model=pi0.Pi0Config(
            action_horizon=10,
            max_token_len=96,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotDroidHitlDataConfig(
            repo_id="hitl_loadcoffee_all4",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_PI0_DROID_PARAMS),
        freeze_filter=pi0.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
        # Same warmup:decay ratio as the RoboCasa HITL LoRA configs -- no domain-specific tuning
        # done yet for real-world data; treat as a starting point pending the smoke-test run.
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=800,
            peak_lr=2.5e-5,
            decay_steps=20_000,
            decay_lr=2.5e-6,
        ),
        num_train_steps=20_000,
        save_interval=2_500,  # see pi0_robocasa_coffeesetupmug_hitl_lora's comment -- disk budget
        keep_period=2_500,
        batch_size=8,
        num_workers=2,
        project_name="semantic-corrections",
        assets_base_dir="/mnt/hdd3/sa53925/openpi-robocasa/assets",
        checkpoint_base_dir="/mnt/hdd3/sa53925/openpi-robocasa/checkpoints",
    ),
    TrainConfig(
        # Real-world task #2, identical recipe to pi0_droid_loadcoffee_hitl_lora (see its comments
        # above) -- LoRA finetune of pi0_droid on 5 pooled real-world ToastCroissant HITL demos.
        # Separate repo_id/checkpoint dir: per-task checkpoints, data never combined across tasks.
        # acting_agent verified "human"/"robot" only (no "steered") on all 5 episodes, 2026-09-15.
        name="pi0_droid_toastcroissant_hitl_lora",
        model=pi0.Pi0Config(
            action_horizon=10,
            max_token_len=96,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotDroidHitlDataConfig(
            repo_id="hitl_toastcroissant_all5",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(_PI0_DROID_PARAMS),
        freeze_filter=pi0.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        ema_decay=None,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=800,
            peak_lr=2.5e-5,
            decay_steps=20_000,
            decay_lr=2.5e-6,
        ),
        num_train_steps=20_000,
        save_interval=2_500,
        keep_period=2_500,
        batch_size=8,
        num_workers=2,
        project_name="semantic-corrections",
        assets_base_dir="/mnt/hdd3/sa53925/openpi-robocasa/assets",
        checkpoint_base_dir="/mnt/hdd3/sa53925/openpi-robocasa/checkpoints",
    ),
]

if len({config.name for config in _CONFIGS}) != len(_CONFIGS):
    raise ValueError("Config names must be unique.")
_CONFIGS_DICT = {config.name: config for config in _CONFIGS}


def cli() -> TrainConfig:
    return tyro.extras.overridable_config_cli({k: (k, v) for k, v in _CONFIGS_DICT.items()})


def get_config(config_name: str) -> TrainConfig:
    """Get a config by name."""
    if config_name not in _CONFIGS_DICT:
        closest = difflib.get_close_matches(config_name, _CONFIGS_DICT.keys(), n=1, cutoff=0.0)
        closest_str = f" Did you mean '{closest[0]}'? " if closest else ""
        raise ValueError(f"Config '{config_name}' not found.{closest_str}")

    return _CONFIGS_DICT[config_name]
