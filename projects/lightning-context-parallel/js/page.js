/* BibTeX copy, interactive layout examples, and nav scroll-spy. Loaded last. */
(function () {
  'use strict';

  function bindCopy(btn, getText) {
    if (!btn) return;
    var timer = 0;
    function done(ok) {
      btn.textContent = ok ? 'Copied' : 'Press Ctrl+C';
      btn.classList.toggle('ok', ok);
      clearTimeout(timer);
      timer = setTimeout(function () { btn.textContent = 'Copy'; btn.classList.remove('ok'); }, 1800);
    }
    btn.addEventListener('click', function () {
      var text = getText();
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(function () { done(true); }, function () { done(false); });
      } else {
        done(false);
      }
    });
  }

  function initBibCopy() {
    var btn = document.getElementById('copy-bib'), pre = document.getElementById('bib-text');
    if (!btn || !pre) return;
    bindCopy(btn, function () { return pre.textContent; });
  }

  var EXAMPLES = {
    ulysses: {
      title: 'Ulysses',
      code:
        'import os, torch, torch.distributed as dist\n' +
        'from fcp.fused import FcpAttention\n\n' +
        'rank = int(os.environ["LOCAL_RANK"])\n' +
        'torch.cuda.set_device(rank)\n' +
        'dist.init_process_group("nccl", device_id=torch.device("cuda", rank))\n' +
        'N = dist.get_world_size()\n\n' +
        'seq_len, num_heads, head_dim = 32760, 40, 128\n' +
        'attn = FcpAttention(dist.group.WORLD, seq_len, num_heads, head_dim)\n\n' +
        'q, k, v = (torch.randn(1, seq_len // N, num_heads, head_dim, device="cuda", dtype=torch.bfloat16) for _ in range(3))\n' +
        'out = attn(q, k, v)'
    },
    allgather: {
      title: 'K/V all-gather',
      code:
        'import os, torch, torch.distributed as dist\n' +
        'from fcp.fused import FcpAttention\n\n' +
        'rank = int(os.environ["LOCAL_RANK"])\n' +
        'torch.cuda.set_device(rank)\n' +
        'dist.init_process_group("nccl", device_id=torch.device("cuda", rank))\n' +
        'N = dist.get_world_size()\n\n' +
        'seq_len, num_heads, num_kv_heads, head_dim = 65536, 32, 8, 128\n' +
        'attn = FcpAttention(\n' +
        '    dist.group.WORLD, seq_len, num_heads, head_dim,\n' +
        '    Hkv=num_kv_heads, causal=True, zigzag=True, all_kv=True,\n' +
        ')\n\n' +
        'q = torch.randn(1, seq_len // N, num_heads, head_dim, device="cuda", dtype=torch.bfloat16)\n' +
        'k = torch.randn(1, seq_len // N, num_kv_heads, head_dim, device="cuda", dtype=torch.bfloat16)\n' +
        'v = torch.randn_like(k)\n' +
        'out = attn(q, k, v)'
    },
    ulysses_ag: {
      title: 'Ulysses + K/V all-gather',
      code:
        'import os, torch, torch.distributed as dist\n' +
        'from fcp.fused import FcpAttention\n\n' +
        'rank = int(os.environ["LOCAL_RANK"])\n' +
        'torch.cuda.set_device(rank)\n' +
        'dist.init_process_group("nccl", device_id=torch.device("cuda", rank))\n' +
        'N = dist.get_world_size()\n\n' +
        'seq_len, num_heads, num_kv_heads, head_dim = 65536, 64, 8, 128\n' +
        'attn = FcpAttention(\n' +
        '    dist.group.WORLD, seq_len, num_heads, head_dim,\n' +
        '    Hkv=num_kv_heads, causal=True, zigzag=True, hybrid_u=4,\n' +
        ')\n\n' +
        'q = torch.randn(1, seq_len // N, num_heads, head_dim, device="cuda", dtype=torch.bfloat16)\n' +
        'k = torch.randn(1, seq_len // N, num_kv_heads, head_dim, device="cuda", dtype=torch.bfloat16)\n' +
        'v = torch.randn_like(k)\n' +
        'out = attn(q, k, v)'
    },
    passq: {
      title: 'Pass-Q',
      code:
        'import os, torch, torch.distributed as dist\n' +
        'from fcp.fused import FcpAttention\n\n' +
        'rank = int(os.environ["LOCAL_RANK"])\n' +
        'torch.cuda.set_device(rank)\n' +
        'dist.init_process_group("nccl", device_id=torch.device("cuda", rank))\n' +
        'N = dist.get_world_size()\n\n' +
        'q_len, kv_len, num_heads, head_dim = 4096, 65536, 40, 128\n' +
        'attn = FcpAttention(\n' +
        '    dist.group.WORLD, q_len, num_heads, head_dim,\n' +
        '    own_kv=False, passq=True,\n' +
        ')\n\n' +
        'q = torch.randn(1, q_len // N, num_heads, head_dim, device="cuda", dtype=torch.bfloat16)\n' +
        'k = torch.randn(1, kv_len // N, num_heads, head_dim, device="cuda", dtype=torch.bfloat16)\n' +
        'v = torch.randn_like(k)\n' +
        'out = attn(q, k, v)'
    },
    ulysses_passq: {
      title: 'Ulysses + Pass-Q',
      code:
        'import os, torch, torch.distributed as dist\n' +
        'from fcp.fused import FcpAttention\n\n' +
        'rank = int(os.environ["LOCAL_RANK"])\n' +
        'torch.cuda.set_device(rank)\n' +
        'dist.init_process_group("nccl", device_id=torch.device("cuda", rank))\n' +
        'N = dist.get_world_size()\n\n' +
        'seq_len, num_heads, head_dim = 32760, 40, 128\n' +
        'attn = FcpAttention(\n' +
        '    dist.group.WORLD, seq_len, num_heads, head_dim,\n' +
        '    own_kv=False, passq=True, passq_u=4,\n' +
        ')\n\n' +
        'q, k, v = (torch.randn(1, seq_len // N, num_heads, head_dim, device="cuda", dtype=torch.bfloat16) for _ in range(3))\n' +
        'out = attn(q, k, v)'
    }
  };

  function highlightPy(code) {
    var esc = function (s) { return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); };
    var tok = /(#[^\n]*)|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|\b(import|from|as|for|in|def|return|if|else|with)\b|\b(True|False|None)\b|\b(\d+)\b|\b(FcpAttention)\b/g;
    var out = '', last = 0, m;
    while ((m = tok.exec(code)) !== null) {
      out += esc(code.slice(last, m.index));
      var cls = m[1] ? 'tok-cm' : m[2] ? 'tok-str' : m[3] ? 'tok-kw' : m[4] ? 'tok-lit' : m[5] ? 'tok-num' : 'tok-cls';
      out += '<span class="' + cls + '">' + esc(m[0]) + '</span>';
      last = tok.lastIndex;
    }
    return out + esc(code.slice(last));
  }

  var VIZ = {
    ulysses: {
      note: 'Each GPU holds all S tokens for H/N heads. Spare warp sends Q, K, V by head; epilogue writes O back.',
      svg:
        '<svg viewBox="0 0 280 176" xmlns="http://www.w3.org/2000/svg">' +
        '<defs><marker id="a1" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 1L7 4L0 7z" fill="#b45309"/></marker></defs>' +
        '<text x="140" y="14" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="9.5" fill="#5c687d">1D ALL-TO-ALL (N GPUs)</text>' +
        '<g font-family="JetBrains Mono,monospace" font-size="9" text-anchor="middle">' +
        '<rect x="14" y="26" width="54" height="58" rx="4" fill="#fff" stroke="#d5dce8"/><text x="41" y="40" fill="#0f1b33" font-weight="500">GPU 0</text>' +
        '<rect x="20" y="46" width="42" height="10" rx="2" fill="#1d5fa8" opacity=".85"/><rect x="20" y="59" width="42" height="8" rx="2" fill="#0f766e" opacity=".8"/><rect x="20" y="70" width="42" height="8" rx="2" fill="#5b50b8" opacity=".8"/>' +
        '<rect x="80" y="26" width="54" height="58" rx="4" fill="#fff" stroke="#d5dce8"/><text x="107" y="40" fill="#0f1b33" font-weight="500">GPU 1</text>' +
        '<rect x="86" y="46" width="42" height="10" rx="2" fill="#1d5fa8" opacity=".85"/><rect x="86" y="59" width="42" height="8" rx="2" fill="#0f766e" opacity=".8"/><rect x="86" y="70" width="42" height="8" rx="2" fill="#5b50b8" opacity=".8"/>' +
        '<rect x="146" y="26" width="54" height="58" rx="4" fill="#fff" stroke="#d5dce8"/><text x="173" y="40" fill="#0f1b33" font-weight="500">GPU 2</text>' +
        '<rect x="152" y="46" width="42" height="10" rx="2" fill="#1d5fa8" opacity=".85"/><rect x="152" y="59" width="42" height="8" rx="2" fill="#0f766e" opacity=".8"/><rect x="152" y="70" width="42" height="8" rx="2" fill="#5b50b8" opacity=".8"/>' +
        '<rect x="212" y="26" width="54" height="58" rx="4" fill="#fff" stroke="#d5dce8"/><text x="239" y="40" fill="#0f1b33" font-weight="500">GPU 3</text>' +
        '<rect x="218" y="46" width="42" height="10" rx="2" fill="#1d5fa8" opacity=".85"/><rect x="218" y="59" width="42" height="8" rx="2" fill="#0f766e" opacity=".8"/><rect x="218" y="70" width="42" height="8" rx="2" fill="#5b50b8" opacity=".8"/>' +
        '</g>' +
        '<path d="M41 90 C41 110, 107 110, 107 90 M107 90 C107 110, 173 110, 173 90 M173 90 C173 110, 239 110, 239 90 M41 90 C41 124, 239 124, 239 90" fill="none" stroke="#b45309" stroke-width="1.2" opacity=".75" marker-end="url(#a1)"/>' +
        '<text x="140" y="138" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="9" fill="#b45309">Q, K, V by head &rarr; / O &larr;</text>' +
        '<g font-family="JetBrains Mono,monospace" font-size="8.5" fill="#4a566b">' +
        '<rect x="28" y="152" width="10" height="8" rx="1.5" fill="#1d5fa8"/><text x="43" y="159">Q</text>' +
        '<rect x="74" y="152" width="10" height="8" rx="1.5" fill="#0f766e"/><text x="89" y="159">K</text>' +
        '<rect x="120" y="152" width="10" height="8" rx="1.5" fill="#5b50b8"/><text x="135" y="159">V</text>' +
        '<text x="172" y="159" fill="#5c687d">S tokens, H/N heads</text>' +
        '</g></svg>'
    },
    allgather: {
      note: 'Q and O stay local (S/N tokens, H heads). Spare warp broadcasts K and V to all peers in sequence order.',
      svg:
        '<svg viewBox="0 0 280 176" xmlns="http://www.w3.org/2000/svg">' +
        '<defs><marker id="a2" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 1L7 4L0 7z" fill="#0f766e"/></marker></defs>' +
        '<text x="140" y="14" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="9.5" fill="#5c687d">K/V ALL-GATHER (N GPUs)</text>' +
        '<g font-family="JetBrains Mono,monospace" font-size="9" text-anchor="middle">' +
        '<rect x="14" y="26" width="54" height="62" rx="4" fill="#fff" stroke="#d5dce8"/><text x="41" y="40" fill="#0f1b33" font-weight="500">GPU 0</text>' +
        '<rect x="20" y="46" width="14" height="10" rx="2" fill="#1d5fa8"/><text x="48" y="54" font-size="7.5" fill="#4a566b">Q0</text>' +
        '<rect x="20" y="61" width="42" height="9" rx="2" fill="#0f766e" opacity=".85"/><rect x="20" y="73" width="42" height="9" rx="2" fill="#5b50b8" opacity=".85"/>' +
        '<rect x="80" y="26" width="54" height="62" rx="4" fill="#fff" stroke="#d5dce8"/><text x="107" y="40" fill="#0f1b33" font-weight="500">GPU 1</text>' +
        '<rect x="86" y="46" width="14" height="10" rx="2" fill="#1d5fa8"/><text x="114" y="54" font-size="7.5" fill="#4a566b">Q1</text>' +
        '<rect x="86" y="61" width="42" height="9" rx="2" fill="#0f766e" opacity=".85"/><rect x="86" y="73" width="42" height="9" rx="2" fill="#5b50b8" opacity=".85"/>' +
        '<rect x="146" y="26" width="54" height="62" rx="4" fill="#fff" stroke="#d5dce8"/><text x="173" y="40" fill="#0f1b33" font-weight="500">GPU 2</text>' +
        '<rect x="152" y="46" width="14" height="10" rx="2" fill="#1d5fa8"/><text x="180" y="54" font-size="7.5" fill="#4a566b">Q2</text>' +
        '<rect x="152" y="61" width="42" height="9" rx="2" fill="#0f766e" opacity=".85"/><rect x="152" y="73" width="42" height="9" rx="2" fill="#5b50b8" opacity=".85"/>' +
        '<rect x="212" y="26" width="54" height="62" rx="4" fill="#fff" stroke="#d5dce8"/><text x="239" y="40" fill="#0f1b33" font-weight="500">GPU 3</text>' +
        '<rect x="218" y="46" width="14" height="10" rx="2" fill="#1d5fa8"/><text x="246" y="54" font-size="7.5" fill="#4a566b">Q3</text>' +
        '<rect x="218" y="61" width="42" height="9" rx="2" fill="#0f766e" opacity=".85"/><rect x="218" y="73" width="42" height="9" rx="2" fill="#5b50b8" opacity=".85"/>' +
        '</g>' +
        '<path d="M41 94 L239 94 M107 94 L107 108 M173 94 L173 108 M41 94 L41 108 M239 94 L239 108" fill="none" stroke="#0f766e" stroke-width="1.3"/>' +
        '<path d="M41 108 L239 108" fill="none" stroke="#0f766e" stroke-width="1.3" stroke-dasharray="3 2" marker-end="url(#a2)"/>' +
        '<text x="140" y="128" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="9" fill="#0f766e">K, V broadcast to all peers</text>' +
        '<text x="140" y="146" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="8.5" fill="#5c687d">Q local (S/N) &middot; K, V full (S) &middot; O local</text>' +
        '</svg>'
    },
    ulysses_ag: {
      note: '2D grid: Ulysses inside u-GPU rows (head split), K/V all-gather across columns.',
      svg:
        '<svg viewBox="0 0 280 176" xmlns="http://www.w3.org/2000/svg">' +
        '<defs><marker id="a3" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 1L7 4L0 7z" fill="#b45309"/></marker>' +
        '<marker id="a3b" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 1L7 4L0 7z" fill="#0f766e"/></marker></defs>' +
        '<text x="140" y="14" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="9.5" fill="#5c687d">2D GRID: ULYSSES (u) &times; K/V ALL-GATHER</text>' +
        '<rect x="24" y="24" width="232" height="46" rx="5" fill="none" stroke="#b45309" stroke-dasharray="3 2" opacity=".6"/>' +
        '<rect x="24" y="88" width="232" height="46" rx="5" fill="none" stroke="#b45309" stroke-dasharray="3 2" opacity=".6"/>' +
        '<g font-family="JetBrains Mono,monospace" font-size="9" text-anchor="middle">' +
        '<rect x="38" y="32" width="66" height="30" rx="4" fill="#fff" stroke="#d5dce8"/><text x="71" y="50" fill="#0f1b33">GPU 0</text>' +
        '<rect x="176" y="32" width="66" height="30" rx="4" fill="#fff" stroke="#d5dce8"/><text x="209" y="50" fill="#0f1b33">GPU 1</text>' +
        '<rect x="38" y="96" width="66" height="30" rx="4" fill="#fff" stroke="#d5dce8"/><text x="71" y="114" fill="#0f1b33">GPU 2</text>' +
        '<rect x="176" y="96" width="66" height="30" rx="4" fill="#fff" stroke="#d5dce8"/><text x="209" y="114" fill="#0f1b33">GPU 3</text>' +
        '</g>' +
        '<path d="M108 47 L170 47" stroke="#b45309" stroke-width="1.3" marker-end="url(#a3)"/>' +
        '<path d="M108 111 L170 111" stroke="#b45309" stroke-width="1.3" marker-end="url(#a3)"/>' +
        '<path d="M71 65 L71 91" stroke="#0f766e" stroke-width="1.3" marker-end="url(#a3b)"/>' +
        '<path d="M209 65 L209 91" stroke="#0f766e" stroke-width="1.3" marker-end="url(#a3b)"/>' +
        '<text x="140" y="42" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="8" fill="#b45309">Ulysses (u)</text>' +
        '<text x="140" y="82" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="8" fill="#0f766e">K, V all-gather</text>' +
        '<text x="140" y="156" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="8.5" fill="#5c687d">H/u heads per GPU &middot; full K, V across N/u</text>' +
        '</svg>'
    },
    passq: {
      note: 'K and V stay stationary (S/N cache per GPU). Spare warp streams Q to peers; epilogue writes partial O back.',
      svg:
        '<svg viewBox="0 0 280 176" xmlns="http://www.w3.org/2000/svg">' +
        '<defs><marker id="a4" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 1L7 4L0 7z" fill="#1d5fa8"/></marker></defs>' +
        '<text x="140" y="14" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="9.5" fill="#5c687d">PASS-Q (STATIONARY KV CACHE)</text>' +
        '<g font-family="JetBrains Mono,monospace" font-size="9" text-anchor="middle">' +
        '<rect x="14" y="26" width="54" height="62" rx="4" fill="#fff" stroke="#d5dce8"/><text x="41" y="40" fill="#0f1b33" font-weight="500">GPU 0</text>' +
        '<rect x="20" y="46" width="42" height="9" rx="2" fill="#1d5fa8" opacity=".85"/>' +
        '<rect x="20" y="59" width="42" height="11" rx="2" fill="#0f766e" opacity=".45"/><rect x="20" y="73" width="42" height="11" rx="2" fill="#5b50b8" opacity=".45"/>' +
        '<rect x="80" y="26" width="54" height="62" rx="4" fill="#fff" stroke="#d5dce8"/><text x="107" y="40" fill="#0f1b33" font-weight="500">GPU 1</text>' +
        '<rect x="86" y="46" width="42" height="9" rx="2" fill="#1d5fa8" opacity=".85"/>' +
        '<rect x="86" y="59" width="42" height="11" rx="2" fill="#0f766e" opacity=".45"/><rect x="86" y="73" width="42" height="11" rx="2" fill="#5b50b8" opacity=".45"/>' +
        '<rect x="146" y="26" width="54" height="62" rx="4" fill="#fff" stroke="#d5dce8"/><text x="173" y="40" fill="#0f1b33" font-weight="500">GPU 2</text>' +
        '<rect x="152" y="46" width="42" height="9" rx="2" fill="#1d5fa8" opacity=".85"/>' +
        '<rect x="152" y="59" width="42" height="11" rx="2" fill="#0f766e" opacity=".45"/><rect x="152" y="73" width="42" height="11" rx="2" fill="#5b50b8" opacity=".45"/>' +
        '<rect x="212" y="26" width="54" height="62" rx="4" fill="#fff" stroke="#d5dce8"/><text x="239" y="40" fill="#0f1b33" font-weight="500">GPU 3</text>' +
        '<rect x="218" y="46" width="42" height="9" rx="2" fill="#1d5fa8" opacity=".85"/>' +
        '<rect x="218" y="59" width="42" height="11" rx="2" fill="#0f766e" opacity=".45"/><rect x="218" y="73" width="42" height="11" rx="2" fill="#5b50b8" opacity=".45"/>' +
        '</g>' +
        '<path d="M41 94 C41 114, 107 114, 107 94 M107 94 C107 114, 173 114, 173 94 M173 94 C173 114, 239 114, 239 94" fill="none" stroke="#1d5fa8" stroke-width="1.3" marker-end="url(#a4)"/>' +
        '<text x="140" y="130" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="9" fill="#1d5fa8">Q &rarr; peers / partial O &larr; merge</text>' +
        '<text x="140" y="148" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="8.5" fill="#5c687d">K, V stationary (1/N per GPU)</text>' +
        '</svg>'
    },
    ulysses_passq: {
      note: '2D grid: Ulysses inside u-GPU rows (head split), Pass-Q across columns with partial-O merge.',
      svg:
        '<svg viewBox="0 0 280 176" xmlns="http://www.w3.org/2000/svg">' +
        '<defs><marker id="a5" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 1L7 4L0 7z" fill="#b45309"/></marker>' +
        '<marker id="a5b" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 1L7 4L0 7z" fill="#1d5fa8"/></marker></defs>' +
        '<text x="140" y="14" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="9.5" fill="#5c687d">2D GRID: ULYSSES (u) &times; PASS-Q</text>' +
        '<rect x="24" y="24" width="232" height="46" rx="5" fill="none" stroke="#b45309" stroke-dasharray="3 2" opacity=".6"/>' +
        '<rect x="24" y="88" width="232" height="46" rx="5" fill="none" stroke="#b45309" stroke-dasharray="3 2" opacity=".6"/>' +
        '<g font-family="JetBrains Mono,monospace" font-size="9" text-anchor="middle">' +
        '<rect x="38" y="32" width="66" height="30" rx="4" fill="#fff" stroke="#d5dce8"/><text x="71" y="50" fill="#0f1b33">GPU 0</text>' +
        '<rect x="176" y="32" width="66" height="30" rx="4" fill="#fff" stroke="#d5dce8"/><text x="209" y="50" fill="#0f1b33">GPU 1</text>' +
        '<rect x="38" y="96" width="66" height="30" rx="4" fill="#fff" stroke="#d5dce8"/><text x="71" y="114" fill="#0f1b33">GPU 2</text>' +
        '<rect x="176" y="96" width="66" height="30" rx="4" fill="#fff" stroke="#d5dce8"/><text x="209" y="114" fill="#0f1b33">GPU 3</text>' +
        '</g>' +
        '<path d="M108 47 L170 47" stroke="#b45309" stroke-width="1.3" marker-end="url(#a5)"/>' +
        '<path d="M108 111 L170 111" stroke="#b45309" stroke-width="1.3" marker-end="url(#a5)"/>' +
        '<path d="M71 65 L71 91" stroke="#1d5fa8" stroke-width="1.3" marker-end="url(#a5b)"/>' +
        '<path d="M209 65 L209 91" stroke="#1d5fa8" stroke-width="1.3" marker-end="url(#a5b)"/>' +
        '<text x="140" y="42" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="8" fill="#b45309">Ulysses (u)</text>' +
        '<text x="140" y="82" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="8" fill="#1d5fa8">Pass-Q + O merge</text>' +
        '<text x="140" y="156" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="8.5" fill="#5c687d">H/u heads &middot; stationary KV per group</text>' +
        '</svg>'
    }
  };

  function initLayoutExamples() {
    var table = document.getElementById('layout-table');
    var titleEl = document.getElementById('layout-code-title');
    var bodyEl = document.getElementById('layout-code-body');
    var vizEl = document.getElementById('layout-viz');
    var copyBtn = document.getElementById('copy-layout');
    if (!table || !titleEl || !bodyEl) return;
    var rows = [].slice.call(table.querySelectorAll('tbody tr[data-layout]'));
    var currentCode = '';
    function select(key) {
      var ex = EXAMPLES[key];
      if (!ex) return;
      rows.forEach(function (r) { r.setAttribute('aria-selected', String(r.dataset.layout === key)); });
      titleEl.textContent = ex.title;
      currentCode = ex.code;
      bodyEl.innerHTML = highlightPy(ex.code);
      if (vizEl && VIZ[key]) {
        vizEl.innerHTML = VIZ[key].svg + '<p class="layout-viz-note">' + VIZ[key].note + '</p>';
      }
    }
    rows.forEach(function (r) {
      r.addEventListener('click', function () { select(r.dataset.layout); });
      r.addEventListener('keydown', function (e) {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); select(r.dataset.layout); }
      });
    });
    select('ulysses');
    bindCopy(copyBtn, function () { return currentCode; });
  }

  function initNav() {
    var links = [].slice.call(document.querySelectorAll('.nav a[href^="#"]'));
    if (!links.length) return;
    var items = links.map(function (a) {
      var id = a.getAttribute('href').slice(1);
      return { id: id, a: a, el: document.getElementById(id) };
    }).filter(function (x) { return x.el; });
    if (!items.length) return;
    function mark(id) {
      items.forEach(function (x) {
        if (x.id === id) x.a.setAttribute('aria-current', 'true');
        else x.a.removeAttribute('aria-current');
      });
    }
    var ticking = false;
    function update() {
      ticking = false;
      var doc = document.documentElement;
      if (window.scrollY < 80) { mark(items[0].id); return; }
      if (window.innerHeight + window.scrollY >= doc.scrollHeight - 24) {
        mark(items[items.length - 1].id);
        return;
      }
      var cutoff = window.innerHeight * 0.35;
      var active = items[0].id;
      for (var i = 0; i < items.length; i++) {
        if (items[i].el.getBoundingClientRect().top <= cutoff) active = items[i].id;
      }
      mark(active);
    }
    function onScroll() {
      if (!ticking) { ticking = true; requestAnimationFrame(update); }
    }
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll, { passive: true });
    items.forEach(function (x) { x.a.addEventListener('click', function () { mark(x.id); }); });
    update();
  }

  function initAuthorPreviews() {
    var links = [].slice.call(document.querySelectorAll('.author-link[href]'));
    if (!links.length || !window.matchMedia('(hover: hover)').matches) return;
    var card = document.createElement('div');
    card.className = 'author-preview';
    card.setAttribute('aria-hidden', 'true');
    card.innerHTML = '<div class="ap-shot-wrap"></div><div class="ap-meta"><span class="ap-name"></span><span class="ap-host"></span></div>';
    document.body.appendChild(card);
    var shotWrap = card.querySelector('.ap-shot-wrap'), nameEl = card.querySelector('.ap-name'), hostEl = card.querySelector('.ap-host');
    var frameCache = new Map();
    var hideTimer = null;
    function show(a) {
      if (hideTimer) { clearTimeout(hideTimer); hideTimer = null; }
      var url = a.href;
      nameEl.textContent = a.textContent;
      hostEl.textContent = a.dataset.host || '';
      var entry = frameCache.get(url);
      if (!entry) {
        var iframe = document.createElement('iframe');
        iframe.className = 'ap-frame';
        iframe.setAttribute('sandbox', 'allow-same-origin allow-scripts');
        iframe.setAttribute('referrerpolicy', 'no-referrer');
        iframe.setAttribute('tabindex', '-1');
        iframe.setAttribute('aria-hidden', 'true');
        iframe.style.opacity = '0';
        entry = { iframe: iframe, loaded: false };
        iframe.addEventListener('load', function () {
          entry.loaded = true;
          iframe.style.opacity = '1';
        }, { once: true });
        iframe.src = url;
        shotWrap.appendChild(iframe);
        frameCache.set(url, entry);
      }
      frameCache.forEach(function (item, key) {
        item.iframe.style.display = key === url ? 'block' : 'none';
      });
      entry.iframe.style.opacity = entry.loaded ? '1' : '0';
      var r = a.getBoundingClientRect();
      var w = 300, left = Math.min(Math.max(12, r.left + r.width / 2 - w / 2), window.innerWidth - w - 12);
      var top = r.bottom + 10;
      card.style.left = left + 'px';
      card.style.top = top + 'px';
      card.classList.add('is-open');
    }
    function hide() { hideTimer = setTimeout(function () { card.classList.remove('is-open'); }, 120); }
    links.forEach(function (a) {
      a.addEventListener('mouseenter', function () { show(a); });
      a.addEventListener('focus', function () { show(a); });
      a.addEventListener('mouseleave', hide);
      a.addEventListener('blur', hide);
    });
    window.addEventListener('scroll', hide, { passive: true });
  }

  var FW_EXAMPLES = {
    diffusers: {
      path: 'examples/wan_diffusers.py',
      code:
        'import argparse\n' +
        'import os\n\n' +
        'import imageio\n' +
        'import lcp_op\n' +
        'import numpy as np\n' +
        'import torch\n' +
        'import torch.distributed as dist\n' +
        'from diffusers import ContextParallelConfig, DiffusionPipeline\n' +
        'from diffusers.models import attention_dispatch\n\n' +
        'parser = argparse.ArgumentParser()\n' +
        'parser.add_argument("--lcp", action="store_true")\n' +
        'parser.add_argument("--out", default="wan.mp4")\n' +
        'args = parser.parse_args()\n\n' +
        'rank = int(os.environ["LOCAL_RANK"])\n' +
        'torch.cuda.set_device(rank)\n' +
        'dist.init_process_group("nccl", device_id=torch.device("cuda", rank))\n\n' +
        'if args.lcp:\n' +
        '    ulysses_attention = attention_dispatch.TemplatedUlyssesAttention.forward\n\n' +
        '    def forward(ctx, query, key, value, *args):\n' +
        '        attn_mask, _, is_causal, scale, _, return_lse = args[:6]\n' +
        '        group = args[-1].context_parallel_config._ulysses_mesh.get_group()\n' +
        '        if attn_mask is not None or is_causal or return_lse or not lcp_op.supported(query, key, group):\n' +
        '            return ulysses_attention(ctx, query, key, value, *args)\n' +
        '        return lcp_op.ulysses(query, key, value, group, scale)\n\n' +
        '    attention_dispatch.TemplatedUlyssesAttention.forward = staticmethod(forward)\n\n' +
        'pipe = DiffusionPipeline.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", torch_dtype=torch.bfloat16).to("cuda")\n' +
        'pipe.transformer.set_attention_backend("_native_cudnn")\n' +
        'pipe.transformer.enable_parallelism(config=ContextParallelConfig(ulysses_degree=dist.get_world_size()))\n\n' +
        'video = pipe(\n' +
        '    prompt="A red fox trots through a snowy pine forest at sunrise, the camera tracks it at ground level.",\n' +
        '    height=480, width=832, num_frames=81, guidance_scale=5.0, num_inference_steps=50,\n' +
        '    generator=torch.Generator("cuda").manual_seed(0), output_type="np",\n' +
        ').frames[0]\n\n' +
        'if rank == 0:\n' +
        '    imageio.mimwrite(args.out, list((video * 255).astype(np.uint8)), fps=16)\n' +
        'dist.destroy_process_group()'
    },
    sglang: {
      path: 'examples/sglang_prefill.py',
      code:
        'from sglang.srt.layers.cp.zigzag import ZigzagCPStrategy\n' +
        'from sglang.srt.mem_cache.memory_pool import KVWriteLoc\n' +
        'from sglang.srt.model_executor.forward_context import get_token_to_kv_pool\n' +
        'from sglang.srt.runtime_context import get_parallel\n\n' +
        'from fcp.fused import FcpAttention\n\n' +
        'KERNELS = {}\n' +
        'PENDING = []\n' +
        'materialize_full_kv = ZigzagCPStrategy.materialize_full_kv\n' +
        'run_attention = ZigzagCPStrategy.run_attention\n\n\n' +
        'def eligible(forward_batch, layer, k) -> bool:\n' +
        '    meta = forward_batch.attn_cp_metadata\n' +
        '    num_prefix = (forward_batch.extend_prefix_lens_cpu or [0])[0]\n' +
        '    return (\n' +
        '        meta.bs == 1\n' +
        '        and num_prefix == 0\n' +
        '        and len(set(meta.split_list)) == 1\n' +
        '        and k is not None\n' +
        '        and layer.sliding_window_size in (None, -1)\n' +
        '        and layer.head_dim == layer.v_head_dim\n' +
        '        and k.shape[0] == meta.total_seq_lens // get_parallel().attn_cp_size\n' +
        '        and k.shape[0] >= 256\n' +
        '    )\n\n\n' +
        'def lcp_materialize_full_kv(self, forward_batch, layer=None, k=None, v=None, swa_loc=None):\n' +
        '    PENDING.clear()\n' +
        '    if swa_loc is None and eligible(forward_batch, layer, k):\n' +
        '        PENDING.append((layer, k, v))\n' +
        '        return None\n' +
        '    return materialize_full_kv(self, forward_batch, layer, k, v, swa_loc)\n\n\n' +
        'def lcp_run_attention(self, q, forward_batch, device, attn_fn, attention_backend=None):\n' +
        '    if not PENDING:\n' +
        '        return run_attention(self, q, forward_batch, device, attn_fn, attention_backend)\n' +
        '    layer, k, v = PENDING.pop()\n' +
        '    group = get_parallel().attn_cp_group.device_group\n' +
        '    q, k4, v4 = (x.reshape(1, q.shape[0], -1, layer.head_dim) for x in (q, k, v))\n' +
        '    key = (q.shape[1], q.shape[2], k4.shape[2], layer.head_dim)\n' +
        '    if key not in KERNELS:\n' +
        '        total = q.shape[1] * group.size()\n' +
        '        KERNELS[key] = FcpAttention(\n' +
        '            group,\n' +
        '            total,\n' +
        '            q.shape[2],\n' +
        '            layer.head_dim,\n' +
        '            Hkv=k4.shape[2],\n' +
        '            dtype=q.dtype,\n' +
        '            causal=True,\n' +
        '            zigzag=True,\n' +
        '            all_kv=True,\n' +
        '        )\n' +
        '    kernel = KERNELS[key]\n' +
        '    out = kernel(q, k4, v4, scale=layer.scaling)\n' +
        '    full = kernel.own_kv[kernel.epoch % 2]\n' +
        '    get_token_to_kv_pool().set_kv_buffer(\n' +
        '        layer,\n' +
        '        KVWriteLoc.for_layer(forward_batch, layer, swa_loc=None),\n' +
        '        full.k[0, : kernel.Sq].reshape(-1, *k.shape[1:]),\n' +
        '        full.v[0, : kernel.Sq].reshape(-1, *v.shape[1:]),\n' +
        '        layer.k_scale,\n' +
        '        layer.v_scale,\n' +
        '    )\n' +
        '    return out[0]\n\n\n' +
        'ZigzagCPStrategy.materialize_full_kv = lcp_materialize_full_kv\n' +
        'ZigzagCPStrategy.run_attention = lcp_run_attention'
    },
    vllm: {
      path: 'examples/lingbot_vllm.py',
      code:
        'import lcp_op\n' +
        'import torch\n' +
        'from vllm_omni.diffusion.models.lingbot_world import transformer as lingbot\n\n' +
        'lingbot_forward = lingbot.LingBotSelfAttention.forward\n\n\n' +
        'def history(cache, chunk, start, sink_tokens):\n' +
        '    if cache.last_start is None:\n' +
        '        return cache.key[:, :0], cache.value[:, :0]\n' +
        '    if start == cache.last_start:\n' +
        '        end = cache.end - chunk\n' +
        '        return cache.key[:, :end], cache.value[:, :end]\n' +
        '    incoming = max(0, min(chunk, sink_tokens - start))\n' +
        '    keep = min(cache.end - cache.sink_end, cache.key.shape[1] - cache.sink_end - incoming - (chunk - incoming))\n' +
        '    parts = [slice(0, cache.sink_end), slice(cache.end - keep, cache.end) if keep > 0 else slice(0, 0)]\n' +
        '    return tuple(torch.cat([t[:, p] for p in parts], 1) for t in (cache.key, cache.value))\n\n\n' +
        'def lcp_forward(self, hidden_states, *, cache, current_start, rotary_emb=None, sink_tokens, update_cache=True):\n' +
        '    if (\n' +
        '        self.ulysses_world_size == 1\n' +
        '        or not isinstance(cache, lingbot.LingBotAttentionCache)\n' +
        '        or hidden_states.shape[0] != 1\n' +
        '    ):\n' +
        '        return lingbot_forward(self, hidden_states, cache=cache, current_start=current_start, rotary_emb=rotary_emb,\n' +
        '                               sink_tokens=sink_tokens, update_cache=update_cache)\n' +
        '    qkv, _ = self.qkv(hidden_states)\n' +
        '    query, key, value = qkv.split((self.tp_inner_dim,) * 3, dim=-1)\n' +
        '    query, key = self.norm_q(query), self.norm_k(key)\n' +
        '    query, key, value = (t.unflatten(2, (self.num_local_heads, self.head_dim)) for t in (query, key, value))\n' +
        '    if rotary_emb is not None:\n' +
        '        query = self.rotary_embedding(query, *rotary_emb)\n' +
        '        key = self.rotary_embedding(key, *rotary_emb)\n' +
        '    chunk = query.shape[1] * self.ulysses_world_size\n' +
        '    k_cache, v_cache = history(cache, chunk, current_start, sink_tokens)\n' +
        '    output, k, v = lcp_op.ulysses_cache(query, key, value, k_cache, v_cache, self.ulysses_group, self.head_dim**-0.5)\n' +
        '    self._update_cache(cache, k, v, current_start, sink_tokens=sink_tokens, update_cache=update_cache)\n' +
        '    return self.o(output.flatten(2, 3))\n\n\n' +
        'lingbot.LingBotSelfAttention.forward = lcp_forward'
    },
    fastframes: {
      path: 'examples/fastframes.py',
      code:
        'import torch\n' +
        'import torch.distributed as dist\n\n' +
        'from fcp.fused import FcpAttention, FcpKVBuffer\n\n' +
        '# 2D Ulysses x Pass-Q with per-layer sharded KV cache\n' +
        'passq = ulysses < world\n' +
        'attn = FcpAttention(\n' +
        '    dist.group.WORLD, tokens, num_heads, head_dim,\n' +
        '    own_kv=False, Hkv=num_heads, dtype=torch.bfloat16,\n' +
        '    passq=passq, passq_u=ulysses if passq else 1,\n' +
        '    passq_shards_kv=1 < ulysses < world,\n' +
        ')\n' +
        'kv_buffers = [FcpKVBuffer(attn, kv_len_local) for _ in range(model.num_layers)]\n\n\n' +
        '@torch.library.custom_op("fastframes_lcp::self_attn", mutates_args=())\n' +
        'def _lcp_self_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:\n' +
        '    return _ACTIVE._run_self_attn(q, k, v)\n\n\n' +
        '# Single compiled block shared across all layers calls:\n' +
        '#   attn(q, k, v, kv=kv_buffers[layer], kv_len=kv_len_local, scale=scale)\n\n' +
        '# CUDA graph capture across all layers:\n' +
        'def capture_fn():\n' +
        '    out = forward()\n' +
        '    attn.cuda_graph_reset()\n' +
        '    return out\n\n' +
        'def before_capture():\n' +
        '    attn.prepare_cuda_graph()\n' +
        '    barrier()\n\n' +
        'graph, output = capture_graph(capture_fn, before_capture=before_capture)'
    }
  };

  function initFrameworkDropdown() {
    var tabs = [].slice.call(document.querySelectorAll('.fw-tab[data-fw]'));
    var body = document.getElementById('fw-code-body');
    var srcLink = document.getElementById('fw-src-link');
    var copyBtn = document.getElementById('copy-fw');
    if (!tabs.length || !body) return;
    var current = '';
    function pick(k) {
      var ex = FW_EXAMPLES[k];
      if (!ex) return;
      current = ex.code;
      tabs.forEach(function (t) { t.setAttribute('aria-selected', String(t.dataset.fw === k)); });
      body.innerHTML = highlightPy(current);
      if (srcLink) {
        srcLink.textContent = ex.path;
      }
    }
    tabs.forEach(function (t) { t.addEventListener('click', function () { pick(t.dataset.fw); }); });
    pick('diffusers');
    bindCopy(copyBtn, function () { return current; });
  }

  function initTheme() {
    var btn = document.getElementById('theme-toggle');
    if (!btn) return;
    var root = document.documentElement;
    function apply(dark) {
      if (dark) root.setAttribute('data-theme', 'dark');
      else root.removeAttribute('data-theme');
      if (window.FCPV && window.FCPV.setTheme) window.FCPV.setTheme(dark);
      window.dispatchEvent(new Event('lcp-theme'));
    }
    var saved = '';
    try { saved = localStorage.getItem('lcp-theme') || ''; } catch (e) {}
    if (saved === 'dark') apply(true);
    btn.addEventListener('click', function () {
      var next = root.getAttribute('data-theme') !== 'dark';
      apply(next);
      try { localStorage.setItem('lcp-theme', next ? 'dark' : 'light'); } catch (e) {}
    });
  }

  function initOverviewPlayer() {
    var root = document.getElementById('overview-player');
    if (!root) return;
    var stage = root.querySelector('.stage'), vid = root.querySelector('video');
    var btn = root.querySelector('.pp'), range = root.querySelector('input[type=range]');
    var ticks = root.querySelector('.ticks'), timeEl = root.querySelector('.time'), fsBtn = root.querySelector('.fs');
    if (!vid || !btn || !range) return;
    if (fsBtn) {
      var syncFs = function () {
        var active = (document.fullscreenElement || document.webkitFullscreenElement) === root;
        fsBtn.setAttribute('aria-pressed', String(active));
        fsBtn.setAttribute('aria-label', active ? 'Exit fullscreen' : 'Enter fullscreen');
        var lbl = fsBtn.querySelector('span');
        if (lbl) lbl.textContent = active ? 'Exit' : 'Fullscreen';
      };
      fsBtn.addEventListener('click', function () {
        var fsEl = document.fullscreenElement || document.webkitFullscreenElement;
        if (fsEl === root) {
          (document.exitFullscreen || document.webkitExitFullscreen || function () {}).call(document);
        } else {
          (root.requestFullscreen || root.webkitRequestFullscreen || function () {}).call(root);
        }
      });
      document.addEventListener('fullscreenchange', syncFs);
      document.addEventListener('webkitfullscreenchange', syncFs);
    }
    var dur = 45, dragging = false;
    function fmt(s) { s = Math.floor(s || 0); return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0'); }
    [5.5, 14.5, 23.0, 31.5, 40.5].forEach(function (mark) {
      var i = document.createElement('i'); i.style.left = (100 * mark / dur) + '%'; ticks.appendChild(i);
    });
    function syncUI() {
      var d = vid.duration && isFinite(vid.duration) ? vid.duration : dur;
      var t = vid.currentTime || 0;
      var pct = d > 0 ? Math.min(100, Math.max(0, 100 * t / d)) : 0;
      if (!dragging) range.value = String(Math.round(pct * 10));
      range.style.setProperty('--p', pct + '%');
      timeEl.textContent = fmt(t) + ' / ' + fmt(d);
      var playing = !vid.paused && !vid.ended;
      btn.setAttribute('aria-pressed', String(playing));
      btn.setAttribute('aria-label', playing ? 'Pause' : 'Play');
    }
    function toggle() {
      if (vid.paused || vid.ended) {
        if (vid.ended) vid.currentTime = 0;
        vid.play().catch(function () {});
      } else vid.pause();
    }
    btn.addEventListener('click', toggle);
    stage.addEventListener('click', toggle);
    stage.addEventListener('keydown', function (e) {
      if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); toggle(); }
      if (e.key === 'ArrowRight') { e.preventDefault(); vid.currentTime = Math.min(vid.duration || dur, vid.currentTime + 3); }
      if (e.key === 'ArrowLeft') { e.preventDefault(); vid.currentTime = Math.max(0, vid.currentTime - 3); }
    });
    range.addEventListener('pointerdown', function () { dragging = true; });
    range.addEventListener('pointerup', function () { dragging = false; });
    range.addEventListener('input', function () {
      var d = vid.duration && isFinite(vid.duration) ? vid.duration : dur;
      vid.currentTime = (Number(range.value) / 1000) * d;
      syncUI();
    });
    ['timeupdate', 'play', 'pause', 'ended', 'loadedmetadata'].forEach(function (ev) {
      vid.addEventListener(ev, syncUI);
    });
    syncUI();
  }

  initBibCopy();
  initLayoutExamples();
  initFrameworkDropdown();
  initOverviewPlayer();
  initAuthorPreviews();
  initTheme();
  initNav();
})();
