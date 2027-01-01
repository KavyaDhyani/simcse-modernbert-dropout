import sys
from typing import Dict, List, Optional

import torch
from safetensors.torch import load_model
from torch.utils.data.dataset import Dataset
from transformers import Trainer
from transformers.utils import logging

# Set path to SentEval
PATH_TO_SENTEVAL = './SentEval'
PATH_TO_DATA = './SentEval/data'

# Import SentEval
sys.path.insert(0, PATH_TO_SENTEVAL)
import senteval
from senteval.sts import SICKRelatednessEval, STSBenchmarkEval

logger = logging.get_logger(__name__)


class CLTrainer(Trainer):
    """
    The standard Hugging Face Trainer with two changes, both taken from the authors' version:
    evaluation runs SentEval on the development sets, and only the best model is kept.
    """

    def evaluate(
        self,
        eval_dataset: Optional[Dataset] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
        eval_senteval_transfer: bool = False,
    ) -> Dict[str, float]:

        # With fp16, accelerate wraps the model's forward in autocast. The authors evaluated
        # in full precision, so use the forward from before the wrapping.
        forward = getattr(self.model, "_original_forward", self.model)

        # SentEval prepare and batcher
        def prepare(params, samples):
            return

        def batcher(params, batch):
            sentences = [' '.join(s) for s in batch]
            batch = self.processing_class(
                sentences,
                return_tensors='pt',
                padding=True,
            )
            batch = {k: v.to(self.args.device) for k, v in batch.items()}
            with torch.no_grad():
                outputs = forward(**batch, output_hidden_states=True, return_dict=True, sent_emb=True)
                pooler_output = outputs.pooler_output
            return pooler_output.cpu()

        # Set params for SentEval (fastmode)
        params = {'task_path': PATH_TO_DATA, 'usepytorch': True, 'kfold': 5}
        params['classifier'] = {'nhid': 0, 'optim': 'rmsprop', 'batch_size': 128,
                                            'tenacity': 3, 'epoch_size': 2}

        se = senteval.engine.SE(params, batcher, prepare)
        self.model.eval()

        # Only the dev scores are used below, so encode only the dev pairs. The authors' version
        # also encoded the train and test pairs every time, about 9 times the work.
        results = {}
        for task, evaluation in [
            ('STSBenchmark', STSBenchmarkEval(PATH_TO_DATA + '/downstream/STS/STSBenchmark')),
            ('SICKRelatedness', SICKRelatednessEval(PATH_TO_DATA + '/downstream/SICK')),
        ]:
            evaluation.datasets = ['dev']
            evaluation.do_prepare(se.params, prepare)
            results[task] = evaluation.run(se.params, batcher)

        if eval_senteval_transfer or self.args.eval_transfer:
            results.update(se.eval(['MR', 'CR', 'SUBJ', 'MPQA', 'SST2', 'TREC', 'MRPC']))

        stsb_spearman = float(results['STSBenchmark']['dev']['spearman'][0])
        sickr_spearman = float(results['SICKRelatedness']['dev']['spearman'][0])

        metrics = {"eval_stsb_spearman": stsb_spearman, "eval_sickr_spearman": sickr_spearman, "eval_avg_sts": (stsb_spearman + sickr_spearman) / 2}
        if eval_senteval_transfer or self.args.eval_transfer:
            avg_transfer = 0
            for task in ['MR', 'CR', 'SUBJ', 'MPQA', 'SST2', 'TREC', 'MRPC']:
                avg_transfer += results[task]['devacc']
                metrics['eval_{}'.format(task)] = results[task]['devacc']
            avg_transfer /= 7
            metrics['eval_avg_transfer'] = avg_transfer

        self.log(metrics)
        return metrics

    def _save_checkpoint(self, model, trial):
        """
        Called by the Trainer only when STS-B dev improved (save_strategy "best"). Like the
        authors' version, write the best model straight into output_dir, replacing the last best.
        """
        output_dir = self.args.output_dir
        self.state.best_model_checkpoint = output_dir
        self.save_model(output_dir)
        if self.is_world_process_zero():
            self.state.save_to_json(f"{output_dir}/trainer_state.json")
        self.accelerator.wait_for_everyone()

    def _save(self, output_dir=None, state_dict=None):
        """
        Save the weights under the names the model uses now. transformers 5 would write
        bert-base-uncased's LayerNorms back under their old names (gamma, beta), and the reload of
        the best model would then skip them.
        """
        self.model._weight_conversions = None
        super()._save(output_dir, state_dict)

    def _load_best_model(self):
        """Reload the best model, and stop if any weight in the file does not match the model."""
        path = f"{self.state.best_model_checkpoint}/model.safetensors"
        logger.info(f"Loading best model from {path} (score: {self.state.best_metric}).")
        missing, unexpected = load_model(self.model, path, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"best model not fully reloaded, missing: {missing}, unexpected: {unexpected}")
