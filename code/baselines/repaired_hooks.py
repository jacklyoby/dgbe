"""Bounded-memory and stable-arithmetic adapters; pinned author files unchanged."""
import ast
import tempfile
from pathlib import Path
import numpy as np
from enhanced_hooks import reduce_features


def split_ball_exact(data, budget=32 * 1024**2):
    """Author's second row-major farthest pair, including ties, without n*n RAM."""
    from scipy.spatial.distance import cdist
    x = data[:, :-1]
    n = len(x)
    step = max(1, budget // max(8*n, 1))
    maximum = -np.inf
    pairs = []
    for start in range(0, n, step):
        distances = cdist(x[start:start+step], x)
        value = distances.max()
        if value < maximum:
            continue
        if value > maximum:
            maximum = value
            pairs = []
        if len(pairs) < 2:
            mask = (distances == maximum).ravel()
            first = int(mask.argmax())
            pairs.append((start + first//n, first % n))
            if len(pairs) < 2 and first+1 < mask.size and mask[first+1:].any():
                second = first+1+int(mask[first+1:].argmax())
                pairs.append((start + second//n, second % n))
    if len(pairs) < 2:
        raise ValueError('Author split needs at least two farthest-pair entries')
    r, c = pairs[1]
    distances = cdist(x, x[[r, c]])
    select = distances[:, 0] < distances[:, 1]
    # Upstream produces shape (0,) for an empty child.
    return [data[select] if select.any() else np.array([]),
            data[~select] if (~select).any() else np.array([])]


def gbrad_disk(data, L, d, geometry, block=128):
    """Same column scaling and random walk; transition matrix lives on disk."""
    from scipy.spatial.distance import cdist
    from sklearn.preprocessing import MinMaxScaler
    balls, radii, centers = geometry(data, L)
    centers = np.asarray(centers)
    radii = np.asarray(radii)
    n = len(balls)
    if n < 2:
        raise ValueError('GBRAD transition matrix requires at least two balls')
    with tempfile.TemporaryDirectory(prefix='gbrad_matrix_') as temp:
        path = Path(temp)/'transition.dat'
        matrix = np.memmap(str(path), mode='w+', shape=(n, n), dtype='float64')
        try:
            scaler = MinMaxScaler()
            for start in range(0, n, block):
                end = min(start+block, n)
                values = cdist(centers[start:end], centers)
                values += radii[None, :]+radii[start:end, None]
                values[np.arange(end-start), np.arange(start, end)] = 0.
                matrix[start:end] = values
                scaler.partial_fit(values)
            for start in range(0, n, block):
                end = min(start+block, n)
                values = scaler.transform(matrix[start:end])
                sums = values.sum(axis=1)
                if np.any(sums == 0):
                    raise np.linalg.LinAlgError('Singular GBRAD row')
                matrix[start:end] = values/sums[:, None]
            matrix.flush()
            phi = np.ones(n)/n
            previous = np.ones(n)
            iterations = 0
            while np.linalg.norm(previous-phi, 1) > .0001:
                previous = phi
                product = np.zeros(n)
                for start in range(0, n, block):
                    product += previous[start:start+block] @ matrix[start:start+block]
                phi = d+(1-d)*product
                iterations += 1
                if iterations > 100000 or not np.isfinite(phi).all():
                    raise FloatingPointError('GBRAD random walk failed to converge')
            scores = np.empty(len(data))
            factor = (1-n/len(data))**(1/3)
            for i, ball in enumerate(balls):
                scores[ball[:, -1].astype(int)] = phi[i]*factor
            return scores
        finally:
            matrix._mmap.close()


class StableRoSAS(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        node = self.generic_visit(node)
        if node.name != 'forward' or not any(a.arg == 'pre_emb_loss' for a in node.args.args):
            return node
        body = []
        for stmt in node.body:
            names = [t.id for t in stmt.targets if isinstance(t, ast.Name)] if isinstance(stmt, ast.Assign) else []
            if 'k1' in names or 'k2' in names:
                continue
            if 'loss' in names:
                body.extend(ast.parse('''
logit1 = loss_emb / pre_emb_loss / self.T if pre_emb_loss != 0 else loss_emb.new_tensor(float('-inf'))
logit2 = loss_score / pre_score_loss / self.T if pre_score_loss != 0 else loss_score.new_tensor(float('-inf'))
logits = torch.stack((logit1, logit2))
if torch.isneginf(logits).all():
    raise FloatingPointError('RoSAS both previous losses are zero; undefined author weights')
weights = torch.softmax(logits, dim=0)
loss = weights[0]*loss_emb + weights[1]*loss_score + self.l2_reg_weight*l2_reg
''').body)
            else:
                body.append(stmt)
        node.body = body
        return node


class CADInference(ast.NodeTransformer):
    def visit_Assign(self, node):
        if (any(isinstance(t, ast.Name) and t.id == 'H' for t in node.targets)
                and isinstance(node.value, ast.Call)
                and any(isinstance(a, ast.Name) and a.id == 'X_inference' for a in node.value.args)):
            result = ast.parse('with torch.no_grad():\n    pass').body[0]
            result.body = [node]
            return result
        return node


def install():
    import enhanced_hooks
    import fast_paper_worker as worker
    enhanced_hooks.install()
    original = worker.ORIGINAL_LOAD

    def load(path, name, definitions_only=False, transform=None):
        path = Path(path)
        if path.name == 'RoSAS.py':
            mod = original(path, name, True, StableRoSAS())
        elif path.name == 'CAD-main.py':
            class Combined:
                def visit(self, tree):
                    if transform:
                        tree = transform.visit(tree)
                    return CADInference().visit(tree)
            mod = original(path, name, True, Combined())
        else:
            mod = original(path, name, definitions_only, transform)
        if path.name == 'GB_generation_with_idx.py':
            mod.spilt_ball_2 = split_ball_exact
        if path.name == 'GBRAD.py':
            mod.GBRAD = lambda data, L, d: gbrad_disk(data, L, d, mod.GettingGranularBalls)
        return mod

    worker.ORIGINAL_LOAD = load
