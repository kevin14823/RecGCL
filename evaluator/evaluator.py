# -*- encoding: utf-8 -*-
# @Time    :   2021/6/25
# @Author  :   Zhichao Feng
# @email   :   fzcbupt@gmail.com

"""
recbole.evaluator.evaluator
#####################################
"""

from recbole.evaluator.register import metrics_dict
from recbole.evaluator.collector import DataStruct
from collections import OrderedDict


class Evaluator(object):
    """
    Evaluator is used to check parameter correctness, and summarize the results of all metrics.
    It now supports evaluating popular and unpopular user groups separately.
    """

    def __init__(self, config):
        self.config = config
        self.metrics = [metric.lower() for metric in self.config["metrics"]]
        self.metric_class = {}
        self.divide = config['divide']

        # 初始化每個指標對應的計算類
        for metric in self.metrics:
            if metric not in metrics_dict:
                raise ValueError(f"Metric '{metric}' is not supported.")
            self.metric_class[metric] = metrics_dict[metric](self.config)

    def evaluate(self, dataobject: DataStruct):
        """Return overall metrics and, when requested, metrics for each activity group."""
        overall = self._calculate_metrics(dataobject)
        if not self.divide:
            return overall

        result = overall.copy()
        head = dataobject.get("rec.is_head")
        for group, mask in (("head", head), ("tail", ~head)):
            if mask.any():
                subset = DataStruct()
                subset._data_dict = dataobject._data_dict.copy()
                for key, rows in dataobject.evaluation_rows().items():
                    subset.set(key, rows[mask])
                metrics = self._calculate_metrics(subset)
            else:
                metrics = dict.fromkeys(overall, float("nan"))
            result.update((f"{group}/{key}", value) for key, value in metrics.items())
        return result

    def _calculate_metrics(self, dataobject: DataStruct):
        """
        Calculate metrics for a single DataStruct.

        Args:
            dataobject (DataStruct): DataStruct containing evaluation data.

        Returns:
            collections.OrderedDict: Metric results for the provided DataStruct.
        """
        group_result = OrderedDict()
        for metric in self.metrics:
            metric_val = self.metric_class[metric].calculate_metric(dataobject)
            group_result.update(metric_val)
        return group_result
