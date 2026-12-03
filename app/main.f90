!> FortInfer command-line interface.
program fortinfer_cli
  use, intrinsic :: iso_fortran_env, only: output_unit, error_unit
  use fortinfer_types
  use fortinfer_capi
  use fortinfer_os, only: os_argument, os_console_utf8, os_read_line
  use fortinfer_cuda, only: gpu_set_mmq, gpu_set_tc, gpu_set_kv_f16, gpu_set_graphs
  use fortinfer_tokenizer, only: tokenizer_chat, tokenizer_chat_next, chat_names
  use fortinfer_sampler, only: sampler_seed
  use fortinfer_lora, only: lora, lora_load
  use fortinfer_math, only: set_cpu_int8
  use fortinfer_finetune, only: finetune_opts_t, finetune_run, lora_activate
  implicit none

  type(engine_t), allocatable :: eng
  type(gen_stats_t) :: stats
  character(len=:), allocatable :: model_path, prompt, system_prompt, arg, errmsg, text, full
  integer  :: n_predict, ctx, top_k, i, nargs, ngl, n_batch
  real(sp) :: temp, top_p
  integer(i64) :: seed
  logical  :: chat, info, tokenize_only, no_bos, ok, seed_set, interactive
  logical  :: shift_on = .true.
  integer, allocatable :: ids(:)
  type(finetune_opts_t) :: ft
  character(len=:), allocatable :: train_path, lora_out, lora_in

  call os_console_utf8()

  ! defaults
  model_path = ''; prompt = ''; system_prompt = ''
  n_predict = 128; ctx = 2048; top_k = 40; ngl = 0; n_batch = 512
  temp = 0.8_sp; top_p = 0.9_sp
  chat = .false.; interactive = .false.; info = .false.; tokenize_only = .false.; no_bos = .false.; seed_set = .false.
  seed = 0
  train_path = ''; lora_out = 'adapter.lora'; lora_in = ''

  nargs = command_argument_count()
  i = 1
  do while (i <= nargs)
    arg = get_arg(i)
    select case (arg)
    case ('-m', '--model');     model_path = next_arg()
    case ('-p', '--prompt');    prompt = next_arg()
    case ('-f', '--file');      prompt = read_file(next_arg())
    case ('-n', '--n-predict'); n_predict = to_int(next_arg())
    case ('-c', '--ctx');       ctx = to_int(next_arg())
    case ('-t', '--temp');      temp = to_real(next_arg())
    case ('--top-p');           top_p = to_real(next_arg())
    case ('--top-k');           top_k = to_int(next_arg())
    case ('-s', '--seed');      seed = int(to_int(next_arg()), i64); seed_set = .true.
    case ('--system');          system_prompt = next_arg()
    case ('-ngl', '--gpu-layers'); ngl = to_int(next_arg())
    case ('-b', '--batch');     n_batch = to_int(next_arg())
    case ('--no-mmq');          call gpu_set_mmq(.false.); call set_cpu_int8(.false.)
    case ('--no-tc');           call gpu_set_tc(.false.)
    case ('--kv-f32');          call gpu_set_kv_f16(.false.)
    case ('--no-graph');        call gpu_set_graphs(.false.)
    case ('--chat');            chat = .true.
    case ('-i', '--interactive'); interactive = .true.; chat = .true.
    case ('--no-shift');        shift_on = .false.
    case ('--info');            info = .true.
    case ('--tokenize');        tokenize_only = .true.
    case ('--no-bos');          no_bos = .true.
    case ('--train');           train_path = next_arg()
    case ('--steps');           ft%steps = to_int(next_arg())
    case ('--lr');              ft%lr = to_real(next_arg())
    case ('--eps');             ft%eps = to_real(next_arg())
    case ('--momentum');        ft%momentum = to_real(next_arg())
    case ('--train-a');         ft%train_a = .true.
    case ('--lora-rank');       ft%rank = to_int(next_arg())
    case ('--lora-alpha');      ft%alpha = to_real(next_arg())
    case ('--train-batch');     ft%batch = to_int(next_arg())
    case ('--train-len');       ft%max_len = to_int(next_arg())
    case ('--eval-every');      ft%eval_every = to_int(next_arg())
    case ('--lora-out');        lora_out = next_arg()
    case ('--lora');            lora_in = next_arg()
    case ('-h', '--help')
      call usage()
      stop
    case default
      write (error_unit, '(a)') 'unknown option: ' // arg
      call usage()
      stop 2, quiet=.true.
    end select
    i = i + 1
  end do

  if (len(model_path) == 0) then
    call usage()
    stop 1, quiet=.true.
  end if

  allocate(eng)
  call engine_load(eng, model_path, ctx, ok, errmsg, vocab_only=tokenize_only, n_gpu_layers=ngl, n_batch=n_batch)
  if (.not. ok) then
    write (error_unit, '(a)') 'error: ' // errmsg
    stop 1, quiet=.true.
  end if

  if (tokenize_only) then
    ids = engine_tokenize(eng, prompt, eng%tok%add_bos .and. .not. no_bos, .not. no_bos)
    write (output_unit, '(*(i0,:," "))') ids
    stop
  end if

  if (info) then
    call print_info()
    if (len(prompt) == 0 .and. .not. interactive) stop   ! --info alone: no generation
  end if
  write (error_unit, '(a)') '[backend] ' // eng%gpu_status

  if (len(lora_in) > 0) then
    call lora_load(lora, eng%cfg, lora_in, ok, errmsg)
    if (.not. ok) then
      write (error_unit, '(a)') 'error: ' // errmsg
      stop 1, quiet=.true.
    end if
    call lora_activate(eng)
    write (error_unit, '(a,i0,a,i0,a)') '[lora] ' // lora_in // ': rank ', lora%r, ', rebuilt from ', &
      lora%n_log, ' training steps'
  end if
  if (len(train_path) > 0) then
    if (seed_set) ft%seed = seed
    ft%chat = chat
    call finetune_run(eng, train_path, ft, lora_out, ok, errmsg)
    if (.not. ok) then
      write (error_unit, '(a)') 'error: ' // errmsg
      stop 1, quiet=.true.
    end if
    if (len(prompt) == 0 .and. .not. interactive) stop 0, quiet=.true.
  end if

  if (chat) then
    full = tokenizer_chat(eng%tok, system_prompt, prompt)
  else
    full = prompt
  end if

  if (.not. seed_set) call system_clock(seed)
  eng%smp%temperature = temp
  eng%smp%top_p = top_p
  eng%smp%top_k = top_k
  call sampler_seed(eng%smp, seed)

  if (interactive) then
    call chat_loop()
    stop 0, quiet=.true.     ! (plain STOP would also report IEEE flags)
  end if

  if (.not. chat) then
    write (output_unit, '(a)', advance='no') prompt
    flush (output_unit)
  end if
  ! long generations shift the context instead of stopping at -c: keep the
  ! whole prompt (the instruction) when it fits in a quarter of the context,
  ! else just the first 4 tokens (attention sink)
  if (shift_on) then
    eng%n_keep = size(engine_tokenize(eng, full, eng%tok%add_bos, .true.))
    if (eng%n_keep > eng%cfg%max_seq / 4) eng%n_keep = 4
    eng%n_keep = max(4, eng%n_keep)
  end if
  call engine_generate(eng, full, n_predict, text, stats, print_piece)
  write (output_unit, '(a)') ''
  if (stats%n_shifted > 0) write (error_unit, '(a,i0,a,i0,a)') '[ctx] context shift: dropped ', &
    stats%n_shifted, ' tokens (kept the first ', eng%n_keep, ')'
  call print_stats()

contains

  !> Multi-turn chat: earlier turns stay in the KV cache, so each turn only
  !> prefills the new user message.  /reset clears, /exit (or EOF) quits.
  subroutine chat_loop()
    character(len=:), allocatable :: line
    logical :: eof
    write (error_unit, '(a)') '[chat] multi-turn mode: /reset = new conversation, /exit = quit'
    line = prompt
    do
      if (len(line) == 0) then
        write (output_unit, '(a)', advance='no') '> '
        flush (output_unit)
        call os_read_line(line, eof)
        if (eof) then
          write (output_unit, '(a)') ''
          exit
        end if
        line = trim(adjustl(line))
        if (line == '/exit' .or. line == '/quit') exit
        if (line == '/reset') then
          eng%n_past = 0
          write (error_unit, '(a)') '[chat] conversation cleared'
          line = ''
          cycle
        end if
        if (len(line) == 0) cycle
      end if
      if (eng%n_past == 0) then
        full = tokenizer_chat(eng%tok, system_prompt, line)
        ! context shift keeps BOS + the system message: the token-count
        ! difference with and without it (special tokens split segments, so
        ! the system block tokenizes the same on its own)
        ! (at least 4 tokens: the first positions act as an attention sink and
        ! dropping them makes the model degenerate, as noted by StreamingLLM)
        if (shift_on) eng%n_keep = min(eng%cfg%max_seq / 2, max(4, &
          size(engine_tokenize(eng, full, eng%tok%add_bos, .true.)) - &
          size(engine_tokenize(eng, tokenizer_chat(eng%tok, '', line), .false., .true.))))
      else
        full = tokenizer_chat_next(eng%tok, line)
      end if
      call engine_generate(eng, full, n_predict, text, stats, print_piece, keep_cache=.true.)
      if (stats%ctx_full) then
        write (error_unit, '(a)') '[chat] context full (-c), starting a new conversation'
        eng%n_past = 0
        full = tokenizer_chat(eng%tok, system_prompt, line)
        call engine_generate(eng, full, n_predict, text, stats, print_piece, keep_cache=.true.)
      end if
      write (output_unit, '(a)') ''
      if (stats%n_shifted > 0) write (error_unit, '(a,i0,a,i0,a)') '[chat] context shift: dropped ', &
        stats%n_shifted, ' old tokens (kept the first ', eng%n_keep, ')'
      call print_stats()
      line = ''
    end do
  end subroutine chat_loop

  subroutine print_stats()
    write (error_unit, '(a,i0,a,f0.2,a)') '[prompt] ', stats%n_prompt, ' tokens, ', &
      rate(stats%n_prompt, stats%prefill_seconds), ' tok/s'
    write (error_unit, '(a,i0,a,f0.2,a,i0,a,i0)') '[decode] ', stats%n_generated, ' tokens, ', &
      rate(stats%n_generated, stats%decode_seconds), ' tok/s   [ctx] ', eng%n_past, '/', eng%cfg%max_seq
  end subroutine print_stats

  subroutine print_piece(piece)
    character(len=*), intent(in) :: piece
    write (output_unit, '(a)', advance='no') piece
    flush (output_unit)
  end subroutine print_piece

  real(dp) function rate(n, secs)
    integer,  intent(in) :: n
    real(dp), intent(in) :: secs
    rate = 0
    if (secs > 0) rate = real(n, dp) / secs
  end function rate

  subroutine print_info()
    associate (c => eng%cfg)
      write (error_unit, '(a)')    'model      : ' // c%name // ' (' // c%arch // ')'
      write (error_unit, '(a,i0)') 'dim        : ', c%dim
      write (error_unit, '(a,i0)') 'hidden_dim : ', c%hidden_dim
      write (error_unit, '(a,i0)') 'layers     : ', c%n_layers
      write (error_unit, '(a,i0,a,i0,a,i0)') 'heads      : ', c%n_heads, ' q / ', c%n_kv_heads, &
        ' kv, head_dim ', c%head_dim
      write (error_unit, '(a,i0)') 'vocab      : ', c%vocab_size
      write (error_unit, '(a,i0,a,i0,a)') 'context    : ', c%max_seq, ' (trained ', c%ctx_train, ')'
      write (error_unit, '(a,es10.3,a,f0.1)') 'rms eps    : ', c%norm_eps, '   rope theta: ', c%rope_theta
      write (error_unit, '(a,l1,a,l1,a,l1)') 'qkv bias   : ', c%has_qkv_bias, '   qk norm: ', &
        c%has_qk_norm, '   tied emb: ', c%tied_embeddings
      if (c%n_expert > 0) write (error_unit, '(a,i0,a,i0,a,i0,a,i0,a,l1,a,l1)') 'moe        : ', &
        c%n_expert, ' experts, top-', c%n_expert_used, ', expert ff ', c%ff_exp, ', shared ff ', c%ff_shexp, &
        ', norm top-k ', c%moe_norm_w, ', full qk norm ', c%qk_norm_full
      write (error_unit, '(a,l1,a,f0.2)') 'rope_freqs : ', allocated(eng%w%rope_freqs), &
        '   rope linear scale: ', c%rope_scale
      if (c%swa_window > 0) write (error_unit, '(a,i0,a,i0,a,f0.1)') 'swa window : ', c%swa_window, &
        ' (pattern ', c%swa_pattern, ')   local rope theta: ', c%rope_theta_swa
      if (c%ffn_gelu .or. c%has_post_norm .or. c%attn_softcap > 0.0_sp) &
        write (error_unit, '(a,l1,a,l1,a,f0.1,a,f0.1,a,f0.2)') 'gemma      : geglu ', c%ffn_gelu, &
        '   post norms ', c%has_post_norm, '   softcap ', c%attn_softcap, ' / ', c%final_softcap, &
        '   embd scale ', c%embd_scale
      if (eng%tok%chat > 0) write (error_unit, '(a)') 'chat       : ' // trim(chat_names(eng%tok%chat))
    end associate
  end subroutine print_info

  function get_arg(k) result(s)
    integer, intent(in) :: k
    character(len=:), allocatable :: s
    s = os_argument(k)          ! UTF-8 even on Windows consoles
  end function get_arg

  function next_arg() result(s)
    character(len=:), allocatable :: s
    if (i + 1 > nargs) then
      write (error_unit, '(a)') 'missing value for ' // arg
      stop 2, quiet=.true.
    end if
    i = i + 1
    s = get_arg(i)
  end function next_arg

  function read_file(path) result(s)
    character(len=*), intent(in) :: path
    character(len=:), allocatable :: s
    integer :: u, ios, n
    open (newunit=u, file=path, access='stream', form='unformatted', action='read', &
          status='old', iostat=ios)
    if (ios /= 0) then
      write (error_unit, '(a)') 'cannot open prompt file: ' // path
      stop 2, quiet=.true.
    end if
    inquire (unit=u, size=n)
    allocate(character(len=n) :: s)
    if (n > 0) read (u, iostat=ios) s
    close (u)
  end function read_file

  integer function to_int(s)
    character(len=*), intent(in) :: s
    integer :: ios
    read (s, *, iostat=ios) to_int
    if (ios /= 0) then
      write (error_unit, '(a)') 'not an integer: ' // s
      stop 2, quiet=.true.
    end if
  end function to_int

  real(sp) function to_real(s)
    character(len=*), intent(in) :: s
    integer :: ios
    read (s, *, iostat=ios) to_real
    if (ios /= 0) then
      write (error_unit, '(a)') 'not a number: ' // s
      stop 2, quiet=.true.
    end if
  end function to_real

  subroutine usage()
    write (error_unit, '(a)') &
      'usage: fortinfer -m model.gguf [-p prompt] [options]', &
      '  -m, --model PATH     GGUF model (llama/mixtral, qwen2/3, qwen2/3 MoE, olmoe, gemma/2/3)', &
      '  -p, --prompt TEXT    prompt text', &
      '  -f, --file PATH      read the prompt from a file', &
      '  -n, --n-predict N    max new tokens (default 128)', &
      '  -c, --ctx N          context length / KV cache size (default 2048)', &
      '  -t, --temp T         temperature, 0 = greedy (default 0.8)', &
      '      --top-p P        nucleus sampling (default 0.9)', &
      '      --top-k K        top-k sampling, 0 = off (default 40)', &
      '  -ngl, --gpu-layers N offload the last N layers to an NVIDIA GPU', &
      '                       (-1 = all layers + output head; default 0 = CPU)', &
      '  -b, --batch N        prompt tokens per prefill pass (default 512, 1 = off)', &
      '  --no-mmq             FP32 activations instead of int8 (GPU prefill: tensor', &
      '                       cores / dp4a; CPU decode: Q4_0..Q5_1, Q8_0)', &
      '  --no-tc              no tensor cores (sm_80+): dp4a int8 prefill, FP32 attention', &
      '  --kv-f32             fp32 GPU KV cache (default fp16: half the VRAM)', &
      '  --no-graph           decode with direct kernel launches instead of a CUDA graph', &
      '  -s, --seed S         RNG seed (default: clock)', &
      '      --chat           wrap prompt in the model chat template (chatml / llama3 /', &
      '                       llama2 / zephyr / gemma, from tokenizer.chat_template)', &
      '      --system TEXT    system message for --chat', &
      '  -i, --interactive    multi-turn chat on stdin (keeps the KV cache between', &
      '                       turns; -p = first message; /reset, /exit)', &
      '      --no-shift       when the context is full: stop (or with -i start over)', &
      '                       instead of dropping the oldest half (context shift)', &
      '      --info           print model hyper-parameters', &
      '      --tokenize       print prompt token ids and exit (loads vocab only)', &
      '      --no-bos         with --tokenize: no BOS, no special-token parsing', &
      'fine-tuning (forward-only LoRA on the quantized model, CPU or GPU):', &
      '      --train FILE     train a LoRA adapter on FILE: one example per line,', &
      '                       "prompt<TAB>answer" (only the answer is learned; with', &
      '                       --chat the prompt uses the chat template) or plain text', &
      '      --steps N        training steps (default 300)', &
      '      --lr X           learning rate (default 2e-4)', &
      '      --eps X          perturbation size (default 1e-3)', &
      '      --momentum B     momentum over the random directions (default 0)', &
      '      --train-a        also train LoRA A (default: B only, as LoRA-FA)', &
      '      --lora-rank R    adapter rank (default 8), --lora-alpha A (default 16)', &
      '      --train-batch N  examples per step (default 4)', &
      '      --train-len N    max tokens per example (default 256)', &
      '      --eval-every N   loss over all examples every N steps (default 50)', &
      '      --lora-out FILE  where to save the adapter (default adapter.lora)', &
      '      --lora FILE      apply a saved adapter when generating'
  end subroutine usage

end program fortinfer_cli
