
// Get HTML elements

const form = document.getElementById('explain-form');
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
            ? 'Compact mode requires the exact 500 selected genes.'
            : 'Full mode requires all 20,531 gene features.';

    result.hidden = true;

    status.textContent = '';

});

// Handle explanation form submission

form.addEventListener('submit', async e => {

    e.preventDefault();

    result.hidden = true;

    status.textContent =
        'Validating and computing SHAP contributions. This may take a while…';

    const button = document.getElementById('submit');

    button.disabled = true;

    try {

        // Send request with CSRF protection

        const response = await fetch('/api/explain', {

            method: 'POST',

            headers: {
                'X-CSRFToken': csrfToken
            },

            body: new FormData(form)

        });

        // Handle login redirects

        if (response.redirected) {

            window.location.href = response.url;

            return;

        }

        // Check server response format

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
                data.error || 'Explanation failed'
            );

        }

        // Display validation results

        status.textContent =
            `Validated ${data.uploaded_samples} sample(s) and ${data.uploaded_features} features.`;

        // Display predicted cancer classification

        document.getElementById('result-title').textContent =
            `${data.prediction} — ${data.cancer_name}`;

        document.getElementById('result-detail').textContent =
            `Sample ${data.sample_number} • ${data.mode} model • predicted-class score ${data.predicted_score.toFixed(2)}%`;

        document.getElementById('result-note').textContent =
            data.explanation_note;

        // Clear previous SHAP chart

        const chart = document.getElementById('shap-bars');

        chart.replaceChildren();

        // Calculate maximum absolute contribution

        const max = Math.max(
            ...data.contributions.map(
                x => Math.abs(x.contribution)
            ),
            1e-9
        );

        // Generate gene contribution bars

        for (const item of data.contributions) {

            const row = document.createElement('div');

            row.className = 'shap-row';

            const heading = document.createElement('div');

            heading.className = 'shap-heading';

            const gene = document.createElement('span');

            gene.textContent = item.gene;

            const score = document.createElement('span');

            score.textContent =
                `${item.contribution >= 0 ? '+' : ''}${item.contribution.toFixed(5)}`;

            heading.append(gene, score);

            const track = document.createElement('div');

            track.className = 'score-track';

            const fill = document.createElement('div');

            fill.className =
                'score-fill ' +
                (item.contribution < 0 ? 'negative' : '');

            fill.style.width =
                `${Math.abs(item.contribution) / max * 100}%`;

            track.append(fill);

            row.append(heading, track);

            chart.append(row);

        }

        // Display explanation results

        result.hidden = false;

    } catch (err) {

        status.textContent = `Error: ${err.message}`;

    } finally {

        button.disabled = false;

    }

});
