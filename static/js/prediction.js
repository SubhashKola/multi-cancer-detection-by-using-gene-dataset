
// Get HTML elements

const form = document.getElementById('predict-form');
const status = document.getElementById('status');
const result = document.getElementById('result');
const mode = document.getElementById('mode');

// Get CSRF security token

const csrfToken = document
    .querySelector('meta[name="csrf-token"]')
    .getAttribute('content');

// Update model requirements

mode.addEventListener('change', () => {

    document.getElementById('requirements').textContent =
        mode.value === 'compact'
            ? 'Compact mode: exactly the 500 selected genes in compact_500_metadata.json.'
            : 'Full mode: exactly the 20,531 genes in model_metadata.json.';

    result.hidden = true;

});

// Handle prediction form submission

form.addEventListener('submit', async e => {

    e.preventDefault();

    result.hidden = true;

    status.textContent = 'Validating and running prediction…';

    const button = document.getElementById('submit');

    button.disabled = true;

    try {

        // Send prediction request with CSRF protection

        const response = await fetch('/api/predict', {

            method: 'POST',

            headers: {
                'X-CSRFToken': csrfToken
            },

            body: new FormData(form)

        });

        // Check whether the login session has expired

        if (response.redirected) {

            window.location.href = response.url;

            return;

        }

        // Handle non-JSON server responses

        const contentType = response.headers.get('content-type');

        if (!contentType || !contentType.includes('application/json')) {

            if (response.status === 400) {

                throw new Error(
                    'Invalid or expired security token. Refresh the page and try again.'
                );

            }

            throw new Error(
                'Unexpected server response. Please try again.'
            );

        }

        const data = await response.json();

        if (!response.ok) {

            throw new Error(
                data.error || 'Prediction failed'
            );

        }

        // Display validation information

        status.textContent =
            `Validated ${data.uploaded_samples} sample(s) with ${data.uploaded_features} genes.`;

        // Display predicted cancer class

        document.getElementById('result-title').textContent =
            `${data.prediction} — ${data.cancer_name}`;

        document.getElementById('result-detail').textContent =
            `Sample ${data.sample_number} • ${data.mode} model • research classification`;

        // Clear previous classification scores

        const scores = document.getElementById('scores');

        scores.replaceChildren();

        // Create classification probability bars

        for (const item of data.scores) {

            const row = document.createElement('div');

            row.className = 'score-row';

            const label = document.createElement('div');

            label.textContent =
                `${item.class} — ${item.name}: ${item.percent.toFixed(2)}%`;

            const track = document.createElement('div');

            track.className = 'score-track';

            const fill = document.createElement('div');

            fill.className = 'score-fill';

            fill.style.width = `${item.percent}%`;

            track.append(fill);

            row.append(label, track);

            scores.append(row);

        }

        // Show prediction results

        result.hidden = false;

    } catch (err) {

        status.textContent = `Error: ${err.message}`;

    } finally {

        button.disabled = false;

    }

});
