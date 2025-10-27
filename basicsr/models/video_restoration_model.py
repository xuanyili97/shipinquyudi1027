# basicsr/models/video_restoration_model.py
import importlib
import torch
from collections import OrderedDict
from copy import deepcopy
from os import path as osp
from tqdm import tqdm
from torch.nn.parallel import DataParallel, DistributedDataParallel

from basicsr.utils.dist_util import get_dist_info
from basicsr.models.base_model import BaseModel
from basicsr.utils import get_root_logger, imwrite, tensor2img

import basicsr.loss as loss


def create_video_model(opt):
    """
    动态从 basicsr.models.archs.<model> 加载 make_model(opt)
    你的新网络文件位于 basicsr/models/archs/ 下，
    文件名 = opt['model'].lower() + '.py'，并实现 make_model(opt) -> nn.Module
    """
    module = importlib.import_module('basicsr.models.archs.' + opt['model'].lower())
    model = module.make_model(opt)
    return model


metric_module = importlib.import_module('basicsr.metrics')


class VideoRestorationModel(BaseModel):
    """
    与 HQS-Conv3D 版网络的接口对齐：
      - feed:   lq:  B,S,3,H,W   gt: B,S,3,H,W
      - fwd:    net(lq) -> pred_center: B,3,H,W
      - loss:   L1(pred_center, gt_center)
      - eval:   保存/评估中心帧
    """
    def __init__(self, opt):
        super(VideoRestorationModel, self).__init__(opt)

        # === 1) 构建网络 ===
        self.net_g = create_video_model(opt)
        self.net_g = self.model_to_device(self.net_g)

        # === 2) 基本设置 ===
        self.n_sequence = int(opt.get('n_sequence', 5))  # 输入序列长度（例如 5）
        load_path = self.opt['path'].get('pretrain_network_g', None)

        # === 3) 加载预训练（如有） ===
        if load_path is not None:
            self.load_network(
                self.net_g,
                load_path,
                self.opt['path'].get('strict_load_g', True),
                param_key=self.opt['path'].get('param_key', 'params')
            )
            print("load_model", load_path)

        # === 4) 读取 stage 并应用两阶段冻结（在建优化器之前） ===
        self.train_stage = self._resolve_train_stage(self.opt)
        self._apply_two_stage_freeze(self.train_stage)

        # === 5) 训练设置 ===
        if self.is_train:
            self.init_training_settings()

        # 像素损失
        self.loss = loss.L1BaseLoss()

        # AMP
        self.scaler = torch.cuda.amp.GradScaler()

    # -------------------------
    # device / ddp / dp
    # -------------------------
    def model_to_device(self, net):
        net = net.to(self.device)
        if self.opt['dist']:
            net = DistributedDataParallel(
                net,
                device_ids=[torch.cuda.current_device()],
                find_unused_parameters=False
            )
        elif self.opt['num_gpu'] > 1:
            net = DataParallel(net)
        return net

    # -------------------------
    # resolve stage (优先顶层，其次 train.stage)
    # -------------------------
    @staticmethod
    def _resolve_train_stage(opt_dict):
        # 优先顶层 stage，其次 train.stage，最后默认为 2
        stage_top = opt_dict.get('stage', None)
        if stage_top is not None:
            return int(stage_top)
        train_block = opt_dict.get('train', {})
        if isinstance(train_block, dict) and ('stage' in train_block):
            return int(train_block['stage'])
        return 2

    # -------------------------
    # two-stage train freeze
    # -------------------------
    def _apply_two_stage_freeze(self, stage: int):
        """
        stage=1: 仅训练数据项/空间先验；冻结名字里含 'temporal' / 'tem' / 'flow' 的参数
        stage=2: 训练全部
        若底层网络实现了 set_train_stage，可直接调用以获得更精细控制。
        """
        logger = get_root_logger()
        if stage == 1:
            frozen = 0
            for n, p in self.net_g.named_parameters():
                low = n.lower()
                # 你的时序模块命名为 tem / temporal，光流相关为 flow
                if ('temporal' in low) or ('tem.' in low) or (low.endswith('.tem')) or ('flow' in low):
                    p.requires_grad = False
                    frozen += 1
            logger.info(f'[Two-Stage] Stage=1: freeze {frozen} temporal/flow params.')
        else:
            # 恢复所有参数可训练（若之前冻结过）
            for _, p in self.net_g.named_parameters():
                p.requires_grad = True
            logger.info('[Two-Stage] Stage=2: train all params.')

        # 可选：若底层网络支持内部阶段切换
        if hasattr(self.net_g, 'set_train_stage') and callable(getattr(self.net_g, 'set_train_stage')):
            try:
                self.net_g.set_train_stage(stage)
            except Exception as e:
                logger.warning(f'net_g.set_train_stage({stage}) call failed: {e}')

    # -------------------------
    # training settings
    # -------------------------
    def init_training_settings(self):
        self.net_g.train()
        self.setup_optimizers()
        self.setup_schedulers()

    def setup_optimizers(self):
        train_opt = self.opt['train']
        optim_params = []
        for k, v in self.net_g.named_parameters():
            if v.requires_grad:
                optim_params.append(v)
            else:
                get_root_logger().warning(f'Params {k} will not be optimized.')

        # 兼容 Adam / AdamW / 其它 torch.optim 优化器
        opt_cfg = deepcopy(train_opt['optim_g'])
        opt_type = opt_cfg.pop('type', 'AdamW')  # 默认 AdamW
        OptimClass = getattr(torch.optim, opt_type)
        self.optimizer_g = OptimClass([{'params': optim_params}], **opt_cfg)
        self.optimizers.append(self.optimizer_g)

    # -------------------------
    # IO
    # -------------------------
    def feed_data(self, data):
        # Loader 返回 (lq, gt, _, _)；lq/gt: B,S,3,H,W
        lq, gt, _, _ = data
        self.lq = lq.to(self.device)  # 统一保持 fp32，由 autocast 管理混精
        self.gt = gt.to(self.device)

    # -------------------------
    # train step
    # -------------------------
    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast():
            # 整段输入 -> 中心帧输出
            pred_center = self.net_g(self.lq)          # B,3,H,W
            center_idx = self.lq.shape[1] // 2
            gt_center = self.gt[:, center_idx]         # B,3,H,W

            loss_dict = OrderedDict()
            loss_dict['l_pix'] = self.loss(pred_center, gt_center)
            l_total = loss_dict['l_pix']

        self.scaler.scale(l_total).backward()
        # 如需梯度裁剪，取消注释两行：
        # self.scaler.unscale_(self.optimizer_g)
        # torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), 0.01)
        self.scaler.step(self.optimizer_g)
        self.scaler.update()

        self.log_dict = self.reduce_loss_dict(loss_dict)
        # 便于可视化
        self.output = pred_center.detach()

    # -------------------------
    # eval
    # -------------------------
    def test(self):
        self.net_g.eval()
        with torch.no_grad():
            pred_center = self.net_g(self.lq)
            self.output = pred_center
        self.net_g.train()

    def non_cached_test(self):
        # 兼容上游接口
        return self.test()

    # -------------------------
    # validation (single center frame)
    # -------------------------
    def dist_validation(self, dataloader, current_iter, tb_logger, save_img, rgb2bgr, use_image):
        return self.nondist_validation(dataloader, current_iter, tb_logger, save_img, rgb2bgr, use_image)

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img, rgb2bgr, use_image):
        with_metrics = self.opt['val'].get('metrics') is not None
        if with_metrics:
            self.metric_results = {metric: 0 for metric in self.opt['val']['metrics'].keys()}

        rank, world_size = get_dist_info()
        if rank == 0:
            pbar = tqdm(total=len(dataloader), unit='image')

        cnt = 0
        for idx, val_data in enumerate(dataloader):
            if idx % world_size != rank:
                continue

            # 兼容原数据项：最后一个元素可能包含路径信息
            try:
                folder_name, img_name = val_data[len(val_data)-1][0][0].split('.')
            except Exception:
                folder_name, img_name = 'val', f'idx{idx:06d}'

            self.feed_data(val_data)
            self.test()

            center_idx = self.lq.shape[1] // 2
            sr_img = tensor2img(self.output, rgb2bgr=rgb2bgr)
            gt_img = tensor2img(self.gt[:, center_idx], rgb2bgr=rgb2bgr)
            lq_img = tensor2img(self.lq[:, center_idx], rgb2bgr=rgb2bgr)

            if save_img:
                save_root = self.opt['path']['visualization']
                save_sr = osp.join(save_root, folder_name, f'{img_name}_res.png')
                save_gt = osp.join(save_root, folder_name, f'{img_name}_gt.png')
                save_lq = osp.join(save_root, folder_name, f'{img_name}_lq.png')
                imwrite(sr_img, save_sr)
                imwrite(gt_img, save_gt)
                imwrite(lq_img, save_lq)

            if with_metrics:
                opt_metric = deepcopy(self.opt['val']['metrics'])
                if use_image:
                    for name, opt_ in opt_metric.items():
                        metric_type = opt_.pop('type')
                        self.metric_results[name] += getattr(metric_module, metric_type)(sr_img, gt_img, **opt_)
                else:
                    # 若实现了基于 tensor 的指标，也可替换为 tensor 版本
                    for name, opt_ in opt_metric.items():
                        metric_type = opt_.pop('type')
                        self.metric_results[name] += getattr(metric_module, metric_type)(
                            torch.from_numpy(sr_img).to(self.device),
                            torch.from_numpy(gt_img).to(self.device),
                            **opt_
                        )

            cnt += 1
            if rank == 0:
                for _ in range(world_size):
                    pbar.update(1)
                    pbar.set_description(f'Test {img_name}')

        if rank == 0:
            pbar.close()

        current_metric = 0.0
        if with_metrics and cnt > 0:
            for metric in self.metric_results.keys():
                self.metric_results[metric] /= cnt
                current_metric = self.metric_results[metric]
            self._log_validation_metric_values(current_iter, tb_logger)
        return current_metric

    def _log_validation_metric_values(self, current_iter, tb_logger):
        log_str = f'Validation,\t'
        for metric, value in self.metric_results.items():
            log_str += f'\t # {metric}: {value:.4f}'
        logger = get_root_logger()
        logger.info(log_str)
        if tb_logger:
            for metric, value in self.metric_results.items():
                tb_logger.add_scalar(f'metrics/{metric}', value, current_iter)

    # -------------------------
    # visuals
    # -------------------------
    def get_current_visuals(self):
        out_dict = OrderedDict()
        center_idx = self.lq.shape[1] // 2 if hasattr(self, 'lq') else 0
        if hasattr(self, 'lq'):
            out_dict['lq'] = self.lq[:, center_idx].detach().cpu()
        if hasattr(self, 'output'):
            out_dict['result'] = self.output.detach().cpu()
        if hasattr(self, 'gt'):
            out_dict['gt'] = self.gt[:, center_idx].detach().cpu()
        return out_dict

    # -------------------------
    # save state
    # -------------------------
    def save(self, epoch, current_iter):
        self.save_network(self.net_g, 'net_g', current_iter)
        self.save_training_state(epoch, current_iter)
