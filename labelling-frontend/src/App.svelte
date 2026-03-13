<script lang="ts">
  import { onMount, tick } from 'svelte';
  import WaveSurfer from 'wavesurfer.js';
  import RegionsPlugin from 'wavesurfer.js/dist/plugins/regions.esm.js';
  import Hover from 'wavesurfer.js/dist/plugins/hover.esm.js';
  import { Play, Pause, Check, X, Trash2, Save, LogOut, CircleDashed, Plus } from 'lucide-svelte';

  // --- Constants & Types ---
  const EMOTIONS = {
    // 0: 'Neutral',
    1: 'Cognitive Load / Hesitation',
    2: 'Cold Anger / Tension',
    3: 'Hot Anger / Aggression',
    4: 'Psychological Distress',
    5: 'Vocal Fry / Disengagement',
  };

  const EMOTION_COLORS = {
    // 0: '#9CA3AF', // Neutral (Tailwind Gray-400 fallback)
    1: '#A89CC8', // Cognitive Load / Hesitation
    2: '#7EB8D4', // Cold Anger / Tension
    3: '#D9381E', // Hot Anger / Aggression
    4: '#3D4FD6', // Psychological Distress
    5: '#6FA898', // Vocal Fry / Disengagement
  };

  type TranscriptLine = { start: number; end: number; text: string; speaker: [string, string] };
  type Label = { id: string; start_time: number; end_time: number; emotion: number; speaker: string; source: 'gemini' | 'manual'; status: 'suggested' | 'accepted' | 'rejected' };
  type CallSummary = { call_id: string; process_id: string; status: string };

  // --- State ---
  let process_id = '';
  let call_id = '';
  let currentCallId = '';
  let currentCallStatus = '';
  let selectedDropdownCall = ''; // Track the dropdown state to allow resetting
  let isLoaded = false;

  let session_id = '';
  
  let previousCalls: CallSummary[] = [];
  let pendingCalls: CallSummary[] = [];
  let suggestedCalls: CallSummary[] = [];
  
  let transcript: TranscriptLine[] = [];
  let labels: Label[] = [];
  let currentTime = 0;
  let isPlaying = false;

  let ws: WaveSurfer;
  let wsRegions: any;
  let waveformContainer: HTMLElement;
  let transcriptContainer: HTMLElement;

  // New region popup state
  let showPopup = false;
  let popupX = 0;
  let popupY = 0;
  let pendingRegion: any = null;
  let selectedEmotion = 0;
  let selectedSpeaker = '';
  let tempIdCounter = 0;

  // Derived state for unique speakers (Index 0 is the actual name based on ["SPEAKER_B", "B_0"])
  $: uniqueSpeakers = [...new Set(transcript.map(l => l?.speaker?.[0]).filter(Boolean))];

  function handleGlobalMouseUp() {
    // If we're tracking a new region and the popup isn't already open
    if (pendingRegion && !showPopup) {
      // Ignore accidental clicks meant for seeking (tiny regions under 100ms)
      if (pendingRegion.end - pendingRegion.start < 0.1) {
        pendingRegion.remove();
        pendingRegion = null;
      } else {
        // Position popup roughly centered below the new region
        const rect = waveformContainer.getBoundingClientRect();
        const duration = ws.getDuration() || 1;
        const midTime = pendingRegion.start + (pendingRegion.end - pendingRegion.start) / 2;
        const percentX = midTime / duration;

        popupX = rect.left + (rect.width * percentX) - 150; // Shift left to center the ~300px popup
        popupX = Math.max(10, Math.min(popupX, window.innerWidth - 340)); // Keep on screen constraints
        popupY = rect.bottom + 10;
        
        // Auto-select the first available speaker if none is currently selected
        if (!selectedSpeaker && uniqueSpeakers.length > 0) {
          selectedSpeaker = uniqueSpeakers[0];
        }

        showPopup = true;
      }
    }
  }

  // --- Helper Functions ---
  function getChannelIdx(speakerStr: string): 0 | 1 | undefined {
    if (speakerStr === 'SPEAKER_A') return 0;
    if (speakerStr === 'SPEAKER_B') return 1;
    return undefined; // Spans both channels (full height) if unknown
  }

  function getRegionColor(emotion: number, status: string) {
    const hex = EMOTION_COLORS[emotion as keyof typeof EMOTION_COLORS] || '#9CA3AF';
    const alpha = status.toLowerCase() === 'suggested' ? 0.3 : 0.6;
    
    // Parse hex to RGBA so WaveSurfer can apply opacity
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }

  // --- API Functions ---
  let API_URL = 'http://localhost:8000/api'; // Update to your backend

  async function fetchPreviousCalls() {
    try {
      const res = await fetch(`${API_URL}/calls`, {'headers': {'X-Session-ID': session_id}});
      previousCalls = await res.json();
    } catch (e) { console.error("Failed to fetch previous calls"); }
  }

  async function fetchSuggestedCalls() {
    try {
      const res = await fetch(`${API_URL}/suggest_calls`, {'headers': {'X-Session-ID': session_id}});
      const data = await res.json();
      pendingCalls = data.pending || [];
      suggestedCalls = data.suggested || [];
    } catch (e) { console.error("Failed to fetch suggested calls"); }
  }

  async function loadCall(pid: string, cid: string) {
    try {
      // URL Encode parameters to prevent special characters (@, :, #, etc) from breaking the fetch route
      const encodedCid = encodeURIComponent(cid);
      const encodedPid = encodeURIComponent(pid);
      
      const res = await fetch(`${API_URL}/calls/${encodedCid}/init?process_id=${encodedPid}`, { method: 'POST', 'headers': {'X-Session-ID': session_id} });
      const data = await res.json();
      if (!res.ok) {
        alert(`API Error: ${res.status}\n${data.detail}`);
        return;
      }
      
      transcript = data.transcript;
      
      // Map backend id to explicit strings to guarantee Svelte reactivity works safely on delete/accept
      labels = (data.labels || []).map((l: any) => ({ ...l, id: String(l.id) }));
      
      currentCallId = data.call_id;
      currentCallStatus = data.status;
      isLoaded = true;

      // Decode the base64 audio string into a Blob URL
      const byteCharacters = atob(data.audio);
      const byteNumbers = new Array(byteCharacters.length);
      for (let i = 0; i < byteCharacters.length; i++) {
        byteNumbers[i] = byteCharacters.charCodeAt(i);
      }
      const byteArray = new Uint8Array(byteNumbers);
      const blob = new Blob([byteArray], { type: 'audio/wav' }); // wav based on your S3 logic
      const audioUrl = URL.createObjectURL(blob);

      await tick();
      initWaveSurfer(audioUrl);
    } catch (e) { 
      alert("Error loading call."); 
      console.error(e);
    }
  }

  async function syncState() {
    if (!currentCallId) return;
    try {
      const encodedCid = encodeURIComponent(currentCallId);
      const res = await fetch(`${API_URL}/calls/${encodedCid}/sync`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Session-ID': session_id },
        body: JSON.stringify({ labels })
      });
      
      const data = await res.json();
      
      // Update local state IDs based on the mapping returned from the backend
      if (data.mapping) {
        labels = labels.map((l: any) => ({
          ...l,
          id: data.mapping[l.id] !== undefined ? String(data.mapping[l.id]) : String(l.id)
        }));
        redrawAllRegions();
      }
    } catch (e) { console.error("Sync failed"); }
  }

  async function submitCall() {
    if (confirm("Are you sure you want to finalize labels for this call?")) {
      await syncState();
      const encodedCid = encodeURIComponent(currentCallId);
      await fetch(`${API_URL}/calls/${encodedCid}/submit`, { method: 'POST', 'headers': {'X-Session-ID': session_id} });
      currentCallStatus = "completed";
      alert("Call completed successfully.");
      reset();
    }
  }

  // --- WaveSurfer Logic ---
  function initWaveSurfer(audioUrl: string) {
    if (ws) ws.destroy();

    ws = WaveSurfer.create({
      container: waveformContainer,
      waveColor: '#4b5563', // gray-600
      progressColor: '#6366f1', // indigo-500
      height: 100,
      cursorColor: '#818cf8',
      normalize: true,
      // No splitChannels: true here! Keep single stereo unified view.
    });

    wsRegions = ws.registerPlugin(RegionsPlugin.create());

    // Add Hover Plugin
    ws.registerPlugin(Hover.create({
      lineColor: '#6366f1',
      lineWidth: 2,
      labelBackground: '#1f2937',
      labelColor: '#fff',
      labelSize: '11px',
    }));

    // 1. Register ALL event listeners BEFORE loading the audio to prevent race conditions
    ws.on('audioprocess', (time) => {
      currentTime = time;
      scrollToActiveTranscript();
    });

    ws.on('play', () => isPlaying = true);
    ws.on('pause', () => isPlaying = false);

    // Render initial regions from labels
    ws.on('ready', () => {
      redrawAllRegions();
    });

    // Handle Manual Region Creation
    wsRegions.enableDragSelection({ color: 'rgba(99, 102, 241, 0.3)' });
    
    wsRegions.on('region-created', (region: any) => {
      // Safely ignore any regions that our own code drew
      if (region.id && region.id.startsWith('saved_')) return;
      
      // If user starts drawing a new region while popup is open, remove old one
      if (pendingRegion && pendingRegion !== region) {
        pendingRegion.remove();
      }
      showPopup = false;
      pendingRegion = region;
    });

    // 2. NOW load the audio (Blob URLs decode so fast they can fire 'ready' instantly)
    ws.load(audioUrl);
  }

  function drawRegion(label: Label) {
    if (!wsRegions) return;
    if (label.status?.toLowerCase() === 'rejected') return; 

    const color = getRegionColor(label.emotion, label.status || 'accepted');
    const channelIdx = getChannelIdx(label.speaker);

    wsRegions.addRegion({
      id: 'saved_' + label.id, // Explicit ID prefix
      start: Number(label.start_time), // Enforce strict numbers
      end: Number(label.end_time),
      color: color,
      channelIdx: channelIdx, // 0 for Top/Left, 1 for Bottom/Right, undefined for Full
      drag: false,
      resize: false
    });
  }

  function redrawAllRegions() {
    if (!wsRegions) return;
    wsRegions.clearRegions();
    labels.forEach(drawRegion);
  }

  // --- UI Interactions ---
  function saveManualRegion() {
    if (!pendingRegion) return;
    const newLabel: Label = {
      id: `temp_${tempIdCounter++}`, // Simple incrementing counter
      start_time: pendingRegion.start,
      end_time: pendingRegion.end,
      emotion: selectedEmotion,
      speaker: selectedSpeaker || 'UNKNOWN',
      source: 'manual',
      status: 'accepted'
    };
    labels = [...labels, newLabel];
    showPopup = false;
    selectedSpeaker = '';
    
    // Safely clear the temporary drawn region before redrawing the permanent one
    const temp = pendingRegion;
    pendingRegion = null;
    temp.remove();
    
    redrawAllRegions();
    syncState();
  }

  function cancelManualRegion() {
    // Only remove if it's actually a temporary drag region
    if (pendingRegion && !pendingRegion.id.startsWith('saved_')) {
      pendingRegion.remove();
    }
    showPopup = false;
    pendingRegion = null;
    selectedSpeaker = '';
  }

  function acceptLabel(id: string) {
    labels = labels.map(l => l.id === id ? { ...l, status: 'accepted' } : l);
    redrawAllRegions();
    syncState();
  }

  function rejectLabel(id: string) {
    labels = labels.map(l => l.id === id ? { ...l, status: 'rejected' } : l);
    redrawAllRegions();
    syncState();
  }
  
  function deleteLabel(id: string) {
    const label = labels.find(l => l.id === id);
    if (!label) return;
    
    if (label.source?.toLowerCase() === 'gemini') {
      // Send back to suggestions
      labels = labels.map(l => l.id === id ? { ...l, status: 'rejected' } : l);
    } else {
      // Totally remove manual ones
      labels = labels.filter(l => l.id !== id);
    }
    redrawAllRegions();
    syncState();
  }

  function seekTo(start: number) {
    if (ws) {
      ws.setTime(start);
      ws.play();
    }
  }

  function scrollToActiveTranscript() {
    if (!transcriptContainer) return;
    const activeEl = transcriptContainer.querySelector('.active-line') as HTMLElement;
    if (activeEl) {
      activeEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  }

  function reset() {
    isLoaded = false;
    currentCallId = '';
    selectedDropdownCall = ''; // Reset the dropdown visually
    transcript = [];
    labels = [];
    if (ws) ws.destroy();
    fetchPreviousCalls();
    fetchSuggestedCalls();
  }

  onMount(async () => {
    let _maybe_api_url = sessionStorage.getItem('API_URL');
    if (_maybe_api_url ?? false) {
      console.log(`Found API_URL: ${_maybe_api_url}`)
      API_URL = _maybe_api_url
    } else {
      API_URL = prompt("Where is the API hosted?", API_URL) || API_URL;
      if (API_URL.endsWith('/')) {
        API_URL = API_URL.slice(0,-1)
      }
      if (!URL.canParse(API_URL)) {
        alert("Could not parse URL, make sure it is correct.")
        location.reload()
      }
      sessionStorage.setItem('API_URL', API_URL);
    }
    try {
      const response = await fetch(API_URL); 
      session_id = (await response.json())?.session_id
      if (!response.ok || session_id === undefined) {
        alert(`API reached, but returned an error: ${response.status}`);
        location.reload();
      }
      console.log("API is reachable! Proceeding...");
    } catch (error) {
      alert(`Could not reach the URL. Make sure it is online and CORS is configured.\nError:${error}`);
      location.reload();
    }
    fetchPreviousCalls();
    fetchSuggestedCalls();
  });

  // Derived state for tables - Added toLowerCase() logic to be bulletproof against backend drift
  $: suggestedLabels = labels.filter(l => l.source?.toLowerCase() === 'gemini' && l.status?.toLowerCase() !== 'accepted');
  $: acceptedLabels = labels.filter(l => l.status?.toLowerCase() === 'accepted');

</script>

<svelte:window on:mouseup={handleGlobalMouseUp} />

<main class="min-h-screen bg-gray-900 text-gray-100 font-sans flex flex-col h-screen">
  
  <!-- Header -->
  <header class="bg-gray-800 border-b border-gray-700 p-4 flex justify-between items-center shadow-md flex-shrink-0">
    <div class="flex items-center gap-4">
      <h1 class="text-xl font-bold tracking-wide text-indigo-400">Audio Annotator</h1>
      {#if currentCallId}
        <span class="bg-gray-700 px-3 py-1 rounded-full text-sm font-mono text-gray-300">Call: {currentCallId}</span>
        <span class="px-3 py-1 rounded-full text-sm font-mono {currentCallStatus == "completed" ? "bg-green-700/40 text-green-100" : "bg-yellow-700/40 text-yellow-100"}">{currentCallStatus}</span>
      {/if}
    </div>
    
    <div class="flex items-center gap-4">
      <select 
        bind:value={selectedDropdownCall}
        class="bg-gray-700 border border-gray-600 rounded-md px-3 py-1.5 text-sm focus:outline-none focus:border-indigo-500 max-w-[150px] sm:max-w-xs text-ellipsis overflow-hidden whitespace-nowrap"
        on:change={(e) => {
          if (selectedDropdownCall) {
            let [cid,pid] = selectedDropdownCall.split(',')
            loadCall(pid, cid)
          };
        }}
      >
        <option value="">Load Previous Call...</option>
        {#each previousCalls as pc}
          <option value="{pc.call_id},{pc.process_id}">{pc.call_id} ({pc.status})</option>
        {/each}
      </select>
      
      {#if isLoaded}
        <button on:click={reset} class="p-2 hover:bg-gray-700 rounded-md transition" title="Exit Call">
          <LogOut size={18} />
        </button>
      {/if}
    </div>
  </header>

  {#if !isLoaded}
    <!-- Entry Screen with Quick Select -->
    <div class="flex-1 overflow-y-auto p-6 flex flex-col items-center">
      
      <!-- Start Labeling Form -->
      <div class="bg-gray-800 p-6 rounded-xl shadow-lg w-full max-w-md border border-gray-700 mt-8">
        <h2 class="text-xl font-semibold mb-6 text-center text-gray-200">Start Labeling</h2>
        <div class="space-y-4">
          <div>
            <label class="block text-sm font-medium text-gray-400 mb-1">Process ID</label>
            <input type="text" bind:value={process_id} class="w-full bg-gray-900 border border-gray-600 rounded p-2 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 transition" placeholder="e.g. PROC_123" />
          </div>
          <div>
            <label class="block text-sm font-medium text-gray-400 mb-1">Call ID</label>
            <input type="text" bind:value={call_id} class="w-full bg-gray-900 border border-gray-600 rounded p-2 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 transition" placeholder="e.g. CALL_789" />
          </div>
          <button 
            on:click={() => loadCall(process_id, call_id)}
            disabled={!process_id || !call_id}
            class="w-full mt-2 bg-indigo-600 hover:bg-indigo-500 disabled:bg-gray-700 disabled:text-gray-500 text-white font-medium py-2 rounded transition shadow-md"
          >
            Fetch Call Data
          </button>
        </div>
      </div>

      <!-- Quick Select Grids -->
      <div class="w-full mt-12 grid grid-cols-1 md:grid-cols-2 gap-8 pb-12">
        
        <!-- Pending Box -->
        <div class="bg-gray-800/60 rounded-xl border border-yellow-600/50 flex flex-col shadow-xl h-96 overflow-hidden">
          <div class="bg-yellow-900/20 p-4 border-b border-yellow-600/30 flex justify-between items-center">
            <CircleDashed class="bg-gray-900 text-xs py-0.5 rounded-full"/>
            <h3 class="text-lg font-bold text-yellow-500 tracking-wide">Pending</h3>
            <span class="bg-gray-900 text-xs px-2 py-0.5 rounded-full">{pendingCalls.length}</span>
          </div>
          <div class="flex-1 overflow-y-auto p-3">
            {#if pendingCalls.length === 0}
              <div class="h-full flex items-center justify-center text-gray-500 text-sm italic">No pending calls found.</div>
            {:else}
              <ul class="space-y-2">
                {#each pendingCalls as pc}
                  <li>
                    <button 
                      on:click={() => loadCall(pc.process_id, pc.call_id)} 
                      class="w-full text-left p-3 rounded-lg bg-gray-900/50 hover:bg-gray-700/80 border border-transparent hover:border-yellow-600/30 transition-all flex flex-col gap-1"
                    >
                      <div class="font-mono text-sm font-semibold text-gray-200">{pc.call_id}</div>
                      <div class="text-xs text-gray-500">Process: <span class="text-gray-400">{pc.process_id}</span></div>
                    </button>
                  </li>
                {/each}
              </ul>
            {/if}
          </div>
        </div>

        <!-- Suggested Box -->
        <div class="bg-gray-800/60 rounded-xl border border-blue-500/50 flex flex-col shadow-xl h-96 overflow-hidden">
          <div class="bg-blue-900/20 p-4 border-b border-blue-500/30 flex justify-between items-center">
            <Plus class="bg-gray-900 text-xs py-0.5 rounded-full"/>
            <h3 class="text-lg font-bold text-blue-400 tracking-wide">Suggested</h3>
            <span class="bg-gray-900 text-xs px-2 py-0.5 rounded-full">{suggestedCalls.length}</span>
          </div>
          <div class="flex-1 overflow-y-auto p-3">
            {#if suggestedCalls.length === 0}
              <div class="h-full flex items-center justify-center text-gray-500 text-sm italic">No suggested calls found.</div>
            {:else}
              <ul class="space-y-2">
                {#each suggestedCalls as sc}
                  <li>
                    <button 
                      on:click={() => loadCall(sc.process_id, sc.call_id)} 
                      class="w-full text-left p-3 rounded-lg bg-gray-900/50 hover:bg-gray-700/80 border border-transparent hover:border-blue-500/30 transition-all flex flex-col gap-1"
                    >
                      <div class="font-mono text-sm font-semibold text-gray-200">{sc.call_id}</div>
                      <div class="text-xs text-gray-500">Process: <span class="text-gray-400">{sc.process_id}</span></div>
                    </button>
                  </li>
                {/each}
              </ul>
            {/if}
          </div>
        </div>

      </div>
    </div>

  {:else}
    
    <div class="flex-1 flex flex-col p-6 gap-6 overflow-hidden">
      <!-- Top Section: Transcript & Player -->
      <div class="grid grid-cols-1 lg:grid-cols-3 gap-6 h-[45vh]">
        
        <!-- Transcript Viewer -->
        <div class="lg:col-span-1 bg-gray-800 rounded-xl border border-gray-700 flex flex-col overflow-hidden shadow-lg">
          <div class="bg-gray-800/80 backdrop-blur border-b border-gray-700 p-3 font-semibold text-sm text-gray-400">
            Transcript Sync
          </div>
          <div bind:this={transcriptContainer} class="flex-1 overflow-y-auto p-4 space-y-3">
            {#each transcript as line}
              {@const start = typeof line?.start === 'number' ? line.start : (parseFloat(line?.start) || 0)}
              {@const end = typeof line?.end === 'number' ? line.end : (parseFloat(line?.end) || 0)}
              {@const isActive = currentTime >= start && currentTime <= end}
              <div 
                class="flex gap-3 text-sm p-2 rounded transition-colors {isActive ? 'active-line bg-indigo-900/40 border-l-2 border-indigo-500' : 'hover:bg-gray-700/50'}"
                on:click={() => seekTo(start)}
              >
                <div class="font-mono text-gray-500 text-xs w-10 mt-0.5">{start.toFixed(1)}</div>
                <div>
                  <span class="font-semibold text-gray-400 text-xs uppercase block mb-0.5">{line?.speaker?.[0] || 'UNKNOWN'}</span>
                  <span class="{isActive ? 'text-indigo-100' : 'text-gray-300'}">{line?.text || ''}</span>
                </div>
              </div>
            {/each}
          </div>
        </div>

        <!-- Audio Player & Timeline -->
        <div class="lg:col-span-2 bg-gray-800 rounded-xl border border-gray-700 p-4 flex flex-col shadow-lg relative">
          <div class="flex justify-between items-center mb-4">
            <h3 class="font-semibold text-gray-400">Audio Workspace</h3>
            <div class="text-xs bg-gray-900 px-2 py-1 rounded text-gray-400">
              Tip: Click and drag on the waveform to create a manual label.
            </div>
          </div>
          
          <div class="flex items-center gap-4 mb-4">
            <button 
              on:click={() => ws.playPause()}
              class="w-12 h-12 flex items-center justify-center bg-indigo-600 hover:bg-indigo-500 rounded-full text-white transition shadow-lg"
            >
              {#if isPlaying}<Pause size={20} />{:else}<Play size={20} class="ml-1" />{/if}
            </button>
            <div class="font-mono text-lg text-indigo-300">
              {currentTime.toFixed(2)}s
            </div>
          </div>

          <div class="flex-1 w-full bg-gray-900 rounded-lg p-2 border border-gray-700 relative" bind:this={waveformContainer}></div>
          
          <!-- Emotion Popup (Absolute Positioned based on click) -->
          {#if showPopup}
            <div 
              class="fixed bg-gray-800 border border-gray-600 p-4 rounded-lg shadow-2xl z-50 w-96"
              style="left: {popupX}px; top: {popupY}px;"
            >
              <h4 class="text-sm font-semibold mb-3 text-gray-300">Select Emotion & Speaker</h4>
              
              <div class="mb-3">
                <div class="flex flex-wrap gap-2">
                  {#if uniqueSpeakers.length === 0}
                    <span class="text-xs text-gray-500 italic">No speakers found</span>
                  {:else}
                    {#each uniqueSpeakers as speaker}
                      <button 
                        class="px-2.5 py-1.5 text-[11px] font-medium rounded border transition-colors {selectedSpeaker === speaker ? 'bg-indigo-600 border-indigo-500 text-white shadow-md' : 'bg-gray-700 border-gray-600 text-gray-400 hover:bg-gray-600 hover:text-gray-200'}"
                        on:click={() => selectedSpeaker = speaker}
                      >
                        {speaker}
                      </button>
                    {/each}
                  {/if}
                </div>
              </div>

              <hr class="border-gray-500 mb-4 w-full">

              <div class="flex flex-wrap gap-2 mb-4">
                {#each Object.entries(EMOTIONS) as [val, label]}
                  {@const hexColor = EMOTION_COLORS[Number(val)] || '#9CA3AF'}
                  {@const isSelected = selectedEmotion === Number(val)}
                  <button 
                    class="px-2.5 py-1.5 text-[12px] font-medium rounded border transition-colors shadow-sm"
                    style="background-color: {isSelected ? hexColor : 'transparent'}; border-color: {hexColor}; color: {isSelected ? '#ffffff' : hexColor};"
                    on:click={() => selectedEmotion = Number(val)}
                  >
                    {label}
                  </button>
                {/each}
              </div>

              <div class="flex justify-end gap-2">
                <button on:click={cancelManualRegion} class="px-3 py-1.5 text-xs bg-gray-700 hover:bg-gray-600 rounded text-gray-300 transition">Cancel</button>
                <button on:click={saveManualRegion} class="px-3 py-1.5 text-xs bg-indigo-600 hover:bg-indigo-500 rounded text-white transition">Save Annotation</button>
              </div>
            </div>
          {/if}

        </div>
      </div>

      <!-- Bottom Section: Tables -->
      <div class="flex-1 grid grid-cols-1 lg:grid-cols-2 gap-6 min-h-0">
        
        <!-- Suggestions Box -->
        <div class="bg-gray-800 rounded-xl border border-gray-700 flex flex-col shadow-lg overflow-hidden">
          <div class="bg-yellow-900/20 border-b border-gray-700 p-3 flex justify-between items-center">
            <span class="font-semibold text-sm text-yellow-500 flex items-center gap-2">
               Gemini Suggestions
            </span>
            <span class="bg-gray-900 text-xs px-2 py-0.5 rounded-full">{suggestedLabels.length}</span>
          </div>
          <div class="flex-1 overflow-y-auto p-2">
            {#if suggestedLabels.length === 0}
              <div class="h-full flex items-center justify-center text-gray-500 text-sm italic">No pending suggestions.</div>
            {:else}
              <table class="w-full text-left text-sm text-gray-300">
                <thead class="text-xs text-gray-500 uppercase bg-gray-900/50">
                  <tr>
                    <th class="px-4 py-2">Time</th>
                    <th class="px-4 py-2">Speaker</th>
                    <th class="px-4 py-2">Emotion</th>
                    <th class="px-4 py-2">Status</th>
                    <th class="px-4 py-2 text-right">Action</th>
                  </tr>
                </thead>
                <tbody class="divide-y divide-gray-700">
                  {#each suggestedLabels as item}
                  <!-- : can only be rejected or suggested, accepts move into accepted labels table -->
                  {@const rejected = item.status?.toLowerCase() === "rejected"}
                    <tr class="hover:bg-gray-700/50 transition">
                      <td class="px-4 py-3 font-mono text-xs">
                        <button class="text-indigo-400 hover:underline" on:click={() => seekTo(item.start_time)}>
                          {item.start_time.toFixed(1)} - {item.end_time.toFixed(1)}
                        </button>
                      </td>
                      <td class="px-4 py-3 font-mono text-xs text-gray-400">{item.speaker || '-'}</td>
                      <td class="px-4 py-3 font-medium" style="color: {EMOTION_COLORS[item.emotion] || '#9CA3AF'}">{EMOTIONS[item.emotion]}</td>
                      <td class="px-4 py-3 {rejected ? 'text-red-400' : 'text-yellow-400'}">{item.status}</td>
                      <td class="px-4 py-3 flex justify-end gap-2">
                        <button on:click={() => acceptLabel(item.id)} class="p-1.5 rounded transition bg-green-900/40 text-green-400 hover:bg-green-600 hover:text-white" title="Accept">
                          <Check size={16} />
                        </button>
                        <button disabled={rejected} on:click={() => rejectLabel(item.id)} class="p-1.5 rounded transition {rejected ? 'bg-gray-400/40 text-gray-400' : 'bg-red-900/40 text-red-400 hover:bg-red-600 hover:text-white'}" title="Reject">
                          <X size={16} />
                        </button>
                      </td>
                    </tr>
                  {/each}
                </tbody>
              </table>
            {/if}
          </div>
        </div>

        <!-- Accepted Labels Box -->
        <div class="bg-gray-800 rounded-xl border border-gray-700 flex flex-col shadow-lg overflow-hidden">
          <div class="bg-green-900/20 border-b border-gray-700 p-3 flex justify-between items-center">
            <span class="font-semibold text-sm text-green-500 flex items-center gap-2">
               Currently Accepted Labels
            </span>
            <span class="bg-gray-900 text-xs px-2 py-0.5 rounded-full">{acceptedLabels.length}</span>
          </div>
          <div class="flex-1 overflow-y-auto p-2">
            {#if acceptedLabels.length === 0}
              <div class="h-full flex items-center justify-center text-gray-500 text-sm italic">No accepted labels yet.</div>
            {:else}
              <table class="w-full text-left text-sm text-gray-300">
                <thead class="text-xs text-gray-500 uppercase bg-gray-900/50">
                  <tr>
                    <th class="px-4 py-2">Time</th>
                    <th class="px-4 py-2">Speaker</th>
                    <th class="px-4 py-2">Emotion</th>
                    <th class="px-4 py-2">Source</th>
                    <th class="px-4 py-2 text-right">Action</th>
                  </tr>
                </thead>
                <tbody class="divide-y divide-gray-700">
                  {#each acceptedLabels as item}
                    <tr class="hover:bg-gray-700/50 transition">
                      <td class="px-4 py-3 font-mono text-xs">
                         <button class="text-indigo-400 hover:underline" on:click={() => seekTo(item.start_time)}>
                          {item.start_time.toFixed(1)} - {item.end_time.toFixed(1)}
                        </button>
                      </td>
                      <td class="px-4 py-3 font-mono text-xs text-gray-400">{item.speaker || '-'}</td>
                      <td class="px-4 py-3 font-medium" style="color: {EMOTION_COLORS[item.emotion] || '#9CA3AF'}">{EMOTIONS[item.emotion]}</td>
                      <td class="px-4 py-3">
                        <span class="px-2 py-0.5 text-[10px] rounded-full uppercase tracking-wider {item.source?.toLowerCase() === 'gemini' ? 'bg-indigo-900/50 text-indigo-300 border border-indigo-700' : 'bg-gray-700 text-gray-300'}">
                          {item.source}
                        </span>
                      </td>
                      <td class="px-4 py-3 text-right">
                        <button on:click={() => deleteLabel(item.id)} class="p-1.5 text-gray-400 hover:text-red-400 hover:bg-gray-700 rounded transition" title="Delete/Reject">
                          <Trash2 size={16} />
                        </button>
                      </td>
                    </tr>
                  {/each}
                </tbody>
              </table>
            {/if}
          </div>
        </div>

      </div>
      
      <!-- Footer Submit -->
      <div class="flex justify-end border-t border-gray-700 pt-4 flex-shrink-0">
        <button 
          on:click={submitCall}
          class="flex items-center gap-2 bg-indigo-600 hover:bg-indigo-500 text-white px-6 py-2.5 rounded-lg font-medium shadow-lg transition"
        >
          <Save size={18} />
          Submit & Finalize Call
        </button>
      </div>

    </div>
  {/if}
</main>

<style>
  :global(:root) {
    color-scheme: dark; /* Tells the browser to use native dark-mode scrollbars & UI across all child elements */
  }

  :global(body) {
    margin: 0;
    background-color: #111827; /* Tailwind gray-900 */
  }
</style>